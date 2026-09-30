import time
import numpy as np
import os
import struct

import onnx
import onnxruntime as ort
from onnx import numpy_helper
import torch
from collections import Counter

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

INPUT_NAME = "input"
INPUT_NALE_1 = "accumulator_white"
INPUT_NAME_2 = "accumulator_black"

N_WARMUP = 100_000
N_BENCH = 1_000_000

FT_MAGIC = b"NNUEFT01"

def position_generator(input_file, target_file, max_positions):
    inputs = np.load(input_file, mmap_mode="r")
    targets = np.load(target_file, mmap_mode="r")

    n = min(max_positions, len(inputs))

    for i in range(n):
        # Attendu pour ton HalfKP :
        # x.shape == (2, 32)
        x = np.asarray(inputs[i])
        target = targets[i].copy()

        yield x, target

def load_feature_transformer(filename):
    with open(filename, "rb") as f:
        magic = f.read(8)
        if magic != FT_MAGIC:
            raise ValueError(f"Invalid FT magic: {magic!r}")

        num_features, hidden_size = struct.unpack("<II", f.read(8))
        num_weights = num_features * hidden_size

        weights = np.frombuffer( f.read(num_weights * 4),dtype="<f4"
        ).reshape( num_features, hidden_size ).copy()

        bias = np.frombuffer(f.read(hidden_size * 4), dtype="<f4").copy()

    return weights, bias

def sigmoid(x):
    return torch.sigmoid(torch.tensor(x))

def squared_sigmoid_error(a, b):
    return (sigmoid(a/400)-sigmoid(b/400))**2

# ====================
# === Quantization ===
# ====================

def preprocess_model(input_model_filename, output_model_filename):
    quant_pre_process(input_model_filename, output_model_filename)

class ChessCalibrationDataReader(CalibrationDataReader):
    def __init__(self, inputs_filename, targets_filename, n_samples, feed_builder):
        self.inputs_filename = inputs_filename
        self.targets_filename = targets_filename
        self.n_samples = n_samples
        self.feed_builder = feed_builder

        self.rewind()

    def get_next(self):
        try:
            x, _ = next(self.generator)
        except StopIteration:
            return None

        return self.feed_builder(x)

    def rewind(self):
        self.generator = iter(
            position_generator(
                self.inputs_filename,
                self.targets_filename,
                self.n_samples,
            )
        )

def quantize_model(
    input_model_filename,
    output_model_filename,
    inputs_filename,
    targets_filename,
    feed_builder,
    n_calibration_samples=100_000,
    calibrate_method=CalibrationMethod.MinMax,
):
    calibration_data_reader = ChessCalibrationDataReader(
        inputs_filename,
        targets_filename,
        n_calibration_samples,
        feed_builder,
    )

    quantize_static(
        model_input=input_model_filename,
        model_output=output_model_filename,
        calibration_data_reader=calibration_data_reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,

        # Seulement les couches denses (pas la couche d'embedding)
        op_types_to_quantize=[
            "Gemm",
            "MatMul",
        ],

        calibrate_method=calibrate_method,
    )

def remove_final_output_qdq(model_filename):
    model = onnx.load(model_filename)
    graph = model.graph

    if len(graph.output) != 1:
        raise RuntimeError(
            f"Expected exactly one graph output, got {len(graph.output)}"
        )

    output_name = graph.output[0].name

    # tensor name -> node qui le produit
    producer = { output: node for node in graph.node for output in node.output }

    # evaluation <- DequantizeLinear
    dq = producer.get(output_name)

    if dq is None or dq.op_type != "DequantizeLinear":
        raise RuntimeError(
            f"Final output {output_name!r} is not produced by DequantizeLinear"
        )

    # DequantizeLinear <- QuantizeLinear
    q = producer.get(dq.input[0])

    if q is None or q.op_type != "QuantizeLinear":
        raise RuntimeError(
            "Final DequantizeLinear is not fed by QuantizeLinear"
        )

    # QuantizeLinear <- Gemm
    linear = producer.get(q.input[0])

    if linear is None or linear.op_type not in ("Gemm", "MatMul"):
        raise RuntimeError(
            "Final QuantizeLinear is not fed by Gemm/MatMul"
        )

    print( "Removing final output QDQ:", linear.name, "->", q.name, "->", dq.name )

    # Avant :
    # Gemm -> evaluation_QuantizeLinear_Input -> QuantizeLinear -> DequantizeLinear -> evaluation
    # Après :
    # Gemm -> evaluation

    linear.output[0] = output_name

    graph.node.remove(q)
    graph.node.remove(dq)

    # Les scale / zero-point de la sortie Q8 ne servent plus.
    q_params = set(q.input[1:])

    for init in list(graph.initializer):
        if init.name in q_params:
            graph.initializer.remove(init)

    onnx.checker.check_model(model)
    onnx.save(model, model_filename)

# ====================
# === Benchmarking ===
# ====================

FULL_INPUT_W = "input"
FULL_INPUT_B = "indices_b"
HEAD_INPUT_W = "accumulator_white"
HEAD_INPUT_B = "accumulator_black"

def make_full_feed(x):
    # x.shape == (2, 32)

    indices_w = np.asarray(x[0], dtype=np.int32)[None, :]
    indices_b = np.asarray(x[1], dtype=np.int32)[None, :]

    return {
        FULL_INPUT_W: indices_w,
        FULL_INPUT_B: indices_b,
    }

def make_head_feed(x, ft_weights, ft_bias):
    indices_w = np.asarray(x[0], dtype=np.int32)
    indices_b = np.asarray(x[1], dtype=np.int32)

    acc_w = (
        ft_weights[indices_w].sum(axis=0, dtype=np.float32)
        + ft_bias
    )
    acc_b = (
        ft_weights[indices_b].sum(axis=0, dtype=np.float32)
        + ft_bias
    )

    return {
        HEAD_INPUT_W: np.ascontiguousarray(
            acc_w[None, :],
            dtype=np.float32,
        ),
        HEAD_INPUT_B: np.ascontiguousarray(
            acc_b[None, :],
            dtype=np.float32,
        )
    }

def prepare_feed_pool(inputs_filename, targets_filename, feed_builder, n_samples=10_000):
    feeds = []

    generator = position_generator(inputs_filename, targets_filename, n_samples)
    for x, _ in generator:
        feeds.append( feed_builder(x) )

    return feeds

def create_session(model_filename, n_threads):
    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    options.intra_op_num_threads = n_threads
    options.inter_op_num_threads = 1

    return ort.InferenceSession(
        model_filename,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

def run_one(session, feed):
    return session.run(
        None,
        feed
    )[0][0, 0]

def benchmark_latency(
    name,
    session_fp32,
    session_int8,
    inputs_filename,
    targets_filename,
    feed_builder,
    n_warmup=N_WARMUP,
    n_bench=N_BENCH,
    pool_size=10_000
):
    """
    Mesure uniquement session.run().
    Les inputs sont déjà prêts.
    """

    feeds = prepare_feed_pool(inputs_filename, targets_filename, feed_builder, pool_size)
    if not feeds:
        raise ValueError("Empty benchmark feed pool")

    # Warmup
    for i in range(n_warmup):
        feed = feeds[i % len(feeds)]
        run_one(session_int8, feed)
        run_one(session_fp32, feed)

    # Benchmark
    sessions = (session_int8, session_fp32)
    session_names = ("int8", "fp32")
    for session, session_name in zip(sessions, session_names):
        timings = np.empty(n_bench, dtype=np.float32)

        for i in range(n_bench):
            feed = feeds[i % len(feeds)]
            t0 = time.perf_counter_ns()
            run_one(session, feed)
            t1 = time.perf_counter_ns()
            timings[i] = t1 - t0

        # ns -> us
        timings /= 1000.0

        print()
        print(f"=== {name} {session_name} ===")
        print(f"mean : {np.mean(timings):.3f} us")
        print(f"min  : {np.min(timings):.3f} us")
        print(f"p50  : {np.percentile(timings, 50):.3f} us")
        print(f"p95  : {np.percentile(timings, 95):.3f} us")
        print(f"p99  : {np.percentile(timings, 99):.3f} us")
        print(f"max  : {np.max(timings):.3f} us")

def benchmark_quality(
    name,
    session_fp32,
    session_int8,
    inputs_filename,
    targets_filename,
    feed_builder,
    n_bench=N_BENCH
):
    """
    Compare FP32 et INT8 sur exactement les mêmes positions.
    """

    generator = position_generator(
        inputs_filename,
        targets_filename,
        n_bench,
    )

    total_abs_fp32_error = 0
    total_abs_int8_error = 0
    total_abs_int8vfp32_error = 0
    total_squared_sigmoid_fp32_error = 0
    total_squared_sigmoid_int8_error = 0
    total_squared_sigmoid_int8vfp32_error = 0
    for x, targ in generator:
        feed = feed_builder(x)
        fp32_predictions = run_one( session_fp32, feed, )
        int8_predictions = run_one( session_int8, feed, )
        # print(fp32_predictions, int8_predictions)
        total_abs_fp32_error += np.abs(fp32_predictions-targ)
        total_abs_int8_error += np.abs(int8_predictions-targ)
        total_abs_int8vfp32_error += np.abs(fp32_predictions-int8_predictions)
        total_squared_sigmoid_fp32_error += squared_sigmoid_error(fp32_predictions, targ)
        total_squared_sigmoid_int8_error += squared_sigmoid_error(int8_predictions, targ)
        total_squared_sigmoid_int8vfp32_error += squared_sigmoid_error(fp32_predictions, int8_predictions)

    # INT8 vs FP32

    mae_fp32 = total_abs_fp32_error / n_bench
    mae_int8 = total_abs_int8_error / n_bench
    mae_int8vfp32 = total_abs_int8vfp32_error / n_bench
    loss_fp32 = total_squared_sigmoid_fp32_error / n_bench
    loss_int8 = total_squared_sigmoid_int8_error / n_bench
    loss_int8vfp32 = total_squared_sigmoid_int8vfp32_error / n_bench

    print()
    print( f"=== {name} QUAL BENCHMARK ===")
    print( f"MAE 8v32:   {mae_int8vfp32:.6f}" )
    print( f"LOSS 8v32:  {loss_int8vfp32:.6f}" )

    print( f"FP32 MAE:   {mae_fp32:.3f} cp" )
    print( f"INT8 MAE:   {mae_int8:.3f} cp" )
    print( f"FP32 LOSS:  {loss_fp32:.6f}" )
    print( f"INT8 LOSS:  {loss_int8:.6f}" )
    print( f"Delta MAE:  {mae_int8 - mae_fp32:+.3f} cp" )
    print( f"Delta LOSS: {loss_int8 - loss_fp32:+.6f}" )

def quantize_models(models_idx):
    for i in models_idx:
        preprocess_model(
            l_fp32onxx[i],
            l_preprocessed[i],
        )
        quantize_model(
            l_preprocessed[i],
            l_int8onxx[i],
            "nn/training-data/idx_nnue_HalfKP_350M_shuffled.npy",
            "nn/training-data/evals_350M_shuffled.npy",
            feed_builder = l_feed_builders[i],
            n_calibration_samples=100_000,
            calibrate_method=CalibrationMethod.MinMax
        )
        remove_final_output_qdq(
            l_int8onxx[i]
        )
        print(f"model {i} quantized")

def benchmark(models_idx):
    inputs_filename = "nn/training-data/idx_nnue_HalfKP_350M_shuffled.npy"
    targets_filename = "nn/training-data/evals_350M_shuffled.npy"
    for i in models_idx:
        fp32_session = create_session(l_fp32onxx[i], 1)
        int8_session = create_session(l_int8onxx[i], 1)
        benchmark_latency(model_names[i], fp32_session, int8_session, inputs_filename, targets_filename, l_feed_builders[i])
        benchmark_quality(model_names[i], fp32_session, int8_session, inputs_filename, targets_filename, l_feed_builders[i])


def inspect_onnx(path):
    model = onnx.load(path)

    node_names = [n.name for n in model.graph.node if n.name]
    duplicate_nodes = {
        name: count
        for name, count in Counter(node_names).items()
        if count > 1
    }

    tensor_outputs = [
        output
        for n in model.graph.node
        for output in n.output
        if output
    ]

    duplicate_outputs = {
        name: count
        for name, count in Counter(tensor_outputs).items()
        if count > 1
    }

    print(f"\n=== {path} ===")
    print("Duplicate node names:", duplicate_nodes)
    print("Duplicate tensor outputs:", duplicate_outputs)

    for init in model.graph.initializer:
        if "output_scale" in init.name or "evaluation_scale" in init.name:
            print("toto")
            print(init.name, numpy_helper.to_array(init))
        arr = numpy_helper.to_array(init)

        print(
            f"{init.name:60s}",
            f"shape={arr.shape!s:20s}",
            f"dtype={arr.dtype}",
        )
    
    print("== FC search ==")
    for i, node in enumerate(model.graph.node):
        if node.op_type in ("Gemm", "MatMul"):
            print(
                i,
                "name =", repr(node.name),
                "type =", node.op_type,
                "inputs =", list(node.input),
                "outputs =", list(node.output),
            )
    for i, node in enumerate(model.graph.node):
        stuff = [
            node.name,
            *node.input,
            *node.output,
        ]

        if any("fc" in str(x).lower() for x in stuff):
            print(
                i,
                node.op_type,
                "name =", repr(node.name),
                "inputs =", list(node.input),
                "outputs =", list(node.output),
            )
        if any("evaluation" in str(x).lower() for x in stuff):
            print(
                i,
                node.op_type,
                "name =", repr(node.name),
                "inputs =", list(node.input),
                "outputs =", list(node.output),
            )

    for node in model.graph.node:
        if node.name == "relu_DequantizeLinear":
            print(
                "FOUND:",
                node.op_type,
                "inputs =", list(node.input),
                "outputs =", list(node.output),
            )

full_feed_builder = make_full_feed
ft_weights, ft_bias = load_feature_transformer("nn/models/nnue/bin/ft_acc_HKP_256_3232_v2.bin")
def head_feed_builder(x):
    return make_head_feed(x, ft_weights, ft_bias)

l_fp32onxx = ("nn/models/nnue/onnx/nnue_768_128_32.onnx", "nn/models/nnue/onnx/nnue_HKP_256_3232_v2.onnx", "nn/models/nnue/onnx/nnue_HKP_256_3232_v2_hd.onnx")
l_preprocessed = ("nn/models/nnue/onnx/preprocessed/nnue_768_128_32.onnx", "nn/models/nnue/onnx/preprocessed/nnue_HKP_256_3232_v2.onnx", "nn/models/nnue/onnx/preprocessed/nnue_HKP_256_3232_v2_hd.onnx")
l_int8onxx = ("nn/models/nnue/onnx/nnue_768_128_32_int8.onnx", "nn/models/nnue/onnx/nnue_HKP_256_3232_v2_int8.onnx", "nn/models/nnue/onnx/nnue_HKP_256_3232_v2_hd_int8.onnx")
l_feed_builders = (None, full_feed_builder, head_feed_builder)
model_names = ("nnue_768_128_32", "nnue_HKP_256_3232_v2", "nnue_HKP_256_3232_v2_hd")

models_to_use = (1,2,)

quantize_models(models_to_use)
benchmark(models_to_use)

inspect_onnx(l_fp32onxx[1])
inspect_onnx(l_fp32onxx[2])
inspect_onnx(l_int8onxx[1])
inspect_onnx(l_int8onxx[2])

