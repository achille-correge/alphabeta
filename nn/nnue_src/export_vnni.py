"""Export uint16-activation / int16-weight NNUE heads (binary version 2, int64 accumulators)."""

import os

import struct
import numpy as np
import onnx
from onnx import numpy_helper


MAGIC = b"NNUEVNN2"
VERSION = 2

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

    w = np.asarray(tensors[w_name])
    if w.dtype != np.dtype("int16"):
        raise TypeError(f"{w_name}: expected int16, got {w.dtype}; requantize the FP32 model")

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
    
    scales = (input_scale, weight_scale, pre_scale, next_scale)
    if not all(np.isfinite(v) and v > 0 for v in scales):
        raise ValueError(f"{layer_name}: scales must be finite and positive")
    if not -32768 <= weight_zp <= 32767:
        raise ValueError(f"{layer_name}: weight zero point is outside int16")
    if not all(0 <= zp <= 65535 for zp in (input_zp, pre_zp, next_zp)):
        raise ValueError(f"{layer_name}: activation zero point is outside uint16")
    for q_name in (input_q_name, linear_output_q_name, next_input_q_name):
        if q_name is not None:
            zp = np.asarray(tensors[f"{q_name}_zero_point"])
            if zp.dtype != np.dtype("uint16"):
                raise TypeError(f"{q_name}: expected uint16 activation zero point")

    # QuantizeBias=False preserves the ONNX bias in FP32. Use int64 in
    # the native engine, since input_scale * weight_scale can be very small.
    expected_bias_scale = float(np.float32(input_scale * weight_scale))
    try:
        b_name = _find_name(tensors, f"{layer_name}.bias")
    except KeyError:
        b_name = _find_name(tensors, f"{layer_name}.bias_quantized")
        bs_name = _find_name(tensors, f"{layer_name}.bias_quantized_scale")
        bzp_name = _find_name(tensors, f"{layer_name}.bias_quantized_zero_point")
        if int(_scalar(tensors, bzp_name)) != 0:
            raise ValueError(f"{layer_name}: bias zero point must be zero")
        if not np.isclose(_scalar(tensors, bs_name), expected_bias_scale,
                          rtol=1e-4, atol=0.0):
            raise ValueError(f"{layer_name}: unexpected bias scale")
        bias = np.asarray(tensors[b_name])
        if bias.dtype not in (np.dtype("int32"), np.dtype("int64")):
            raise TypeError(f"{b_name}: expected int32/int64 bias")
        bias = bias.astype(np.int64)
    else:
        bias_float = np.asarray(tensors[b_name], dtype=np.float64)
        if not np.isfinite(expected_bias_scale) or expected_bias_scale <= 0:
            raise ValueError(f"{layer_name}: invalid bias scale")
        bias_q = np.rint(bias_float / expected_bias_scale)
        # The upper bound is exclusive: float64 rounds INT64_MAX to 2**63.
        if (not np.isfinite(bias_q).all() or
                np.any(bias_q < -(2**63)) or np.any(bias_q >= 2**63)):
            raise OverflowError(f"{layer_name}: bias does not fit int64")
        bias = bias_q.astype(np.int64)

    if w.ndim != 2:
        raise ValueError(
            f"{w_name}: expected 2D weights"
        )

    out_dim, in_dim = w.shape

    if bias.shape != (out_dim,):
        raise ValueError(
            f"Invalid bias shape {bias.shape}"
        )

    if in_dim == 0 or out_dim == 0 or in_dim % 2 != 0:
        raise ValueError(
            "int16 packing requires in_dim % 2 == 0"
        )

    if weight_zp != 0:
        raise ValueError(f"{layer_name}: weight zero point must be zero")

    # Center uint16 inputs by 32768 for signed AVX2 multiplication.
    # sum((qx - zx) * qw) + bias = sum((qx - 32768) * qw) + corrected_bias
    weight_sums = (
        w.astype(np.int32)
        .sum(axis=1, dtype=np.int64)
    )

    # Python integers avoid overflow while checking the corrected bias.
    corrected_bias_values = [int(b) + (32768 - input_zp) * int(total)
                             for b, total in zip(bias, weight_sums)]
    # Same conservative bound as the loader, including intermediate sums.
    dot_bound = in_dim * (32768 * 32768)
    if any(abs(v) > np.iinfo(np.int64).max - dot_bound
           for v in corrected_bias_values):
        raise OverflowError(f"{layer_name}: accumulation may overflow int64")
    corrected_bias = np.asarray(corrected_bias_values, dtype=np.int64)

    # packed[group_k][output][2], outputs padded to a multiple of eight.
    out_padded = _round_up(out_dim, 8)

    groups = in_dim // 2

    packed = np.zeros(
        (groups, out_padded, 2),
        dtype=np.int16,
    )

    unpacked_groups = (
        w
        .reshape(out_dim, groups, 2)
        .transpose(1, 0, 2)
    )

    packed[:, :out_dim, :] = (
        unpacked_groups
    )

    padded_bias = np.zeros(
        out_padded,
        dtype=np.int64,
    )

    padded_bias[:out_dim] = (
        corrected_bias
    )

    if final:
        # Conversion directe :
        #
        # int64 accumulator -> évaluation réelle
        #
        # Aucun passage en int16.
        acc_to_pre = (
            input_scale
            * weight_scale
        )

        pre_to_next = 1.0

    else:
        # int64 accumulator -> QuantizeLinear après Linear
        acc_to_pre = (
            input_scale
            * weight_scale
            / pre_scale
        )

        # QDQ après Linear -> ReLU -> Q couche suivante
        pre_to_next = (
            pre_scale / next_scale
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        factors = np.asarray((*scales, acc_to_pre, pre_to_next), dtype=np.float32)
    if not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError(f"{layer_name}: scales/factors cannot be stored as positive FP32")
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

    dimensions = [(layer["in_dim"], layer["out_dim"]) for layer in layers]
    if dimensions != [(512, 32), (32, 32), (32, 1)]:
        raise ValueError(f"Unsupported native head architecture: {dimensions}")
    os.makedirs(os.path.dirname(output_filename) or ".", exist_ok=True)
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
                    "<HhHH",
                    layer["input_zp"],
                    layer["weight_zp"],
                    layer["pre_zp"],
                    layer["next_zp"],
                )
            )

            f.write(
                np.asarray(
                    layer["bias"],
                    dtype="<i8",
                ).tobytes()
            )

            f.write(
                np.asarray(layer["weights"], dtype="<i2").tobytes(
                    order="C"
                )
            )

    print(
        f"VNNI head exported to "
        f"{output_filename}"
    )

if __name__ == "__main__":
    export_vnni_head(
        "nn/models/nnue/onnx/"
        "nnue_HKP_256_3232_v3_hd_int16.onnx",
    
        "nn/models/nnue/bin/"
        "head_vnni_nnue_HKP_256_3232_v3_int16.bin",
    )
