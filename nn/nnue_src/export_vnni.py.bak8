# FULL ChatGPT

import struct
import numpy as np
import onnx
from onnx import numpy_helper


MAGIC = b"NNUEVNN1"
VERSION = 1

FLAG_RELU = 1
FLAG_FINAL = 2


def _load_initializers(path):
    model = onnx.load(path)

    return {
        init.name: numpy_helper.to_array(init).copy()
        for init in model.graph.initializer
    }


def _scalar(tensors, name):
    x = np.asarray(tensors[name])

    if x.size != 1:
        raise ValueError(f"{name}: expected scalar, got shape {x.shape}")

    return x.reshape(-1)[0].item()


def _find_name(tensors, name):
    """
    Marche avec :
        hl2.weight_quantized
    et :
        model.hl2.weight_quantized
    """
    if name in tensors:
        return name

    model_name = "model." + name

    if model_name in tensors:
        return model_name

    raise KeyError(name)


def _round_up(x, multiple):
    return (x + multiple - 1) // multiple * multiple


def _make_layer(
    tensors,
    layer_name,
    input_q_name,
    linear_output_q_name=None,
    next_input_q_name=None,
    relu=False,
    final=False,
):
    w_name = _find_name(
        tensors,
        f"{layer_name}.weight_quantized",
    )

    ws_name = _find_name(
        tensors,
        f"{layer_name}.weight_scale",
    )

    wzp_name = _find_name(
        tensors,
        f"{layer_name}.weight_zero_point",
    )

    b_name = _find_name(
        tensors,
        f"{layer_name}.bias_quantized",
    )

    bs_name = _find_name(
        tensors,
        f"{layer_name}.bias_quantized_scale",
    )

    bzp_name = _find_name(
        tensors,
        f"{layer_name}.bias_quantized_zero_point",
    )

    w = np.asarray(
        tensors[w_name],
        dtype=np.int8,
    )

    bias = np.asarray(
        tensors[b_name],
        dtype=np.int32,
    )

    weight_scale = float(
        _scalar(tensors, ws_name)
    )

    weight_zp = int(
        _scalar(tensors, wzp_name)
    )

    input_scale = float(
        _scalar(
            tensors,
            f"{input_q_name}_scale",
        )
    )

    input_zp = int(
        _scalar(
            tensors,
            f"{input_q_name}_zero_point",
        )
    )

    if final:
        # Pas de QuantizeLinear après la dernière FC.
        #
        # acc est en unités :
        #
        #     input_scale * weight_scale
        #
        # Donc :
        #
        #     real_output =
        #         acc * input_scale * weight_scale
        #
        # On stocke ce facteur dans acc_to_pre plus bas.

        pre_scale = 1.0
        pre_zp = 0

        next_scale = 1.0
        next_zp = 0

    else:
        pre_scale = float(
            _scalar(
                tensors,
                f"{linear_output_q_name}_scale",
            )
        )

        pre_zp = int(
            _scalar(
                tensors,
                f"{linear_output_q_name}_zero_point",
            )
        )

        next_scale = float(
            _scalar(
                tensors,
                f"{next_input_q_name}_scale",
            )
        )

        next_zp = int(
            _scalar(
                tensors,
                f"{next_input_q_name}_zero_point",
            )
        )
    
    bias_scale = float(
        _scalar(tensors, bs_name)
    )

    bias_zp = int(
        _scalar(tensors, bzp_name)
    )

    if w.ndim != 2:
        raise ValueError(
            f"{w_name}: expected 2D weights"
        )

    out_dim, in_dim = w.shape

    if bias.shape != (out_dim,):
        raise ValueError(
            f"Invalid bias shape {bias.shape}"
        )

    if in_dim % 4 != 0:
        raise ValueError(
            "VNNI packing requires in_dim % 4 == 0"
        )

    # Pour VPDPBUSD, c'est beaucoup plus simple si
    # les poids sont symétriques.
    if weight_zp != 0:
        raise ValueError(
            f"{layer_name}: weight zero point "
            f"is {weight_zp}, expected 0"
        )

    if bias_zp != 0:
        raise ValueError(
            f"{layer_name}: bias zero point "
            f"is {bias_zp}, expected 0"
        )

    expected_bias_scale = (
        input_scale * weight_scale
    )

    if not np.isclose(
        bias_scale,
        expected_bias_scale,
        rtol=1e-4,
        atol=1e-10,
    ):
        raise ValueError(
            f"{layer_name}: unexpected bias scale: "
            f"{bias_scale} vs "
            f"{expected_bias_scale}"
        )

    # -------------------------------------------------
    # Correction du zero-point de l'activation.
    #
    # Ce qu'on veut :
    #
    # sum((qx - zx) * qw) + bias
    #
    # VNNI calcule :
    #
    # sum(qx * qw)
    #
    # donc on transforme le biais en :
    #
    # bias' = bias - zx * sum(qw)
    # -------------------------------------------------

    weight_sums = (
        w.astype(np.int32)
        .sum(axis=1, dtype=np.int64)
    )

    corrected_bias_64 = (
        bias.astype(np.int64)
        - input_zp * weight_sums
    )

    if (
        corrected_bias_64.min()
        < np.iinfo(np.int32).min
        or corrected_bias_64.max()
        > np.iinfo(np.int32).max
    ):
        raise OverflowError(
            f"{layer_name}: corrected bias "
            f"does not fit int32"
        )

    corrected_bias = (
        corrected_bias_64.astype(np.int32)
    )

    # -------------------------------------------------
    # Packing VNNI :
    #
    # packed[group_k][output][4]
    #
    # Pour chaque output :
    #     w[k+0], w[k+1], w[k+2], w[k+3]
    #
    # On pad les outputs à un multiple de 8 :
    # parfait pour AVX-VNNI 256 bits.
    # -------------------------------------------------

    out_padded = _round_up(out_dim, 8)

    groups = in_dim // 4

    packed = np.zeros(
        (groups, out_padded, 4),
        dtype=np.int8,
    )

    unpacked_groups = (
        w
        .reshape(out_dim, groups, 4)
        .transpose(1, 0, 2)
    )

    packed[:, :out_dim, :] = (
        unpacked_groups
    )

    padded_bias = np.zeros(
        out_padded,
        dtype=np.int32,
    )

    padded_bias[:out_dim] = (
        corrected_bias
    )

    if final:
        # Conversion directe :
        #
        # int32 accumulator -> évaluation réelle
        #
        # Aucun passage en uint8.
        acc_to_pre = (
            input_scale
            * weight_scale
        )

        pre_to_next = 1.0

    else:
        # int32 accumulator -> QuantizeLinear après Linear
        acc_to_pre = (
            input_scale
            * weight_scale
            / pre_scale
        )

        # QDQ après Linear -> ReLU -> Q couche suivante
        pre_to_next = (
            pre_scale / next_scale
        )
    print(
        f"{layer_name}: "
        f"{in_dim} -> {out_dim}, "
        f"in_scale={input_scale:g}, "
        f"w_scale={weight_scale:g}, "
        f"in_zp={input_zp}"
    )

    return {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "out_padded": out_padded,
        "flags": (
            (FLAG_RELU if relu else 0)
            | (FLAG_FINAL if final else 0)
        ),
        "input_scale": input_scale,
        "weight_scale": weight_scale,
        "pre_scale": pre_scale,
        "next_scale": next_scale,

        "input_zp": input_zp,
        "weight_zp": weight_zp,
        "pre_zp": pre_zp,
        "next_zp": next_zp,

        "acc_to_pre": acc_to_pre,
        "pre_to_next": pre_to_next,

        "bias": padded_bias,
        "weights": packed,
    }


def export_vnni_head(
    onnx_filename,
    output_filename,
):
    tensors = _load_initializers(
        onnx_filename
    )

    # head-only -> evaluation_*
    # full      -> output_*

    layers = [
        _make_layer(
            tensors,
            layer_name="hl2",
            input_q_name="relu",
            linear_output_q_name="linear",
            next_input_q_name="relu_1",
            relu=True,
        ),

        _make_layer(
            tensors,
            layer_name="hl3",
            input_q_name="relu_1",
            linear_output_q_name="linear_1",
            next_input_q_name="relu_2",
            relu=True,
        ),

        _make_layer(
            tensors,
            layer_name="fc",
            input_q_name="relu_2",
            relu=False,
            final=True,
        ),
    ]

    with open(output_filename, "wb") as f:
        f.write(MAGIC)

        f.write(
            struct.pack(
                "<II",
                VERSION,
                len(layers),
            )
        )

        for layer in layers:
            # Dimensions + flags
            f.write(
                struct.pack(
                    "<IIII",
                    layer["in_dim"],
                    layer["out_dim"],
                    layer["out_padded"],
                    layer["flags"],
                )
            )

            # Scales
            f.write(
                struct.pack(
                    "<ffffff",
                    layer["input_scale"],
                    layer["weight_scale"],
                    layer["pre_scale"],
                    layer["next_scale"],
                    layer["acc_to_pre"],
                    layer["pre_to_next"],
                )
            )

            # zero points
            f.write(
                struct.pack(
                    "<BbBB",
                    layer["input_zp"],
                    layer["weight_zp"],
                    layer["pre_zp"],
                    layer["next_zp"],
                )
            )

            f.write(
                np.asarray(
                    layer["bias"],
                    dtype="<i4",
                ).tobytes()
            )

            f.write(
                layer["weights"].tobytes(
                    order="C"
                )
            )

    print(
        f"VNNI head exported to "
        f"{output_filename}"
    )

export_vnni_head(
    "nn/models/nnue/onnx/"
    "nnue_HKP_256_3232_v2_hd_int8.onnx",

    "nn/models/nnue/bin/"
    "head_vnni_nnue_HKP_256_3232_v2.bin",
)