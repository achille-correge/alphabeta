from cnn_eval import (
    Net3232,
    Net323232,
    Net326432,
    Net3264646432,
    extract_positions
)

import time
import numpy as np
import os


import onnxruntime as ort
import torch

INPUT_NAME = "input"

N_WARMUP = 10_000
N_BENCH = 1_000_000


def generatoror(input_file, target_file, max_positions):
    inputs = np.load(input_file, mmap_mode='r')
    targets = np.load(target_file, mmap_mode='r')
    for i in range(max_positions):
        x = np.asarray( inputs[i].copy(), dtype=np.float32, )
        x = np.transpose(x, (2, 0, 1))
        x = x[None, ...]
        yield x, targets[i].copy()

def sigmoid(x):
    return torch.sigmoid(torch.tensor(x))

def squared_sigmoid_error(a, b):
    return (sigmoid(a/400)-sigmoid(b/400))**2

# ====================
# === Quantization ===
# ====================

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

def preprocess_model(input_model_filename, output_model_filename):
    quant_pre_process(input_model_filename, output_model_filename)

class ChessCalibrationDataReader(CalibrationDataReader):
    def __init__(
        self,
        inputs_filename,
        targets_filename,
        n_samples,
    ):
        self.generator = iter(
            generatoror(
                inputs_filename,
                targets_filename,
                n_samples,
            )
        )

    def get_next(self):
        try:
            x, _ = next(self.generator)
        except StopIteration:
            return None

        return {
            "input": x
        }

def quantize_model(
    input_model_filename,
    output_model_filename,
    inputs_filename,
    targets_filename,
    n_calibration_samples=100_000,
    calibrate_method=CalibrationMethod.MinMax,
):
    calibration_data_reader = ChessCalibrationDataReader(
        inputs_filename,
        targets_filename,
        n_calibration_samples,
    )

    quantize_static(
        model_input=input_model_filename,
        model_output=output_model_filename,
        calibration_data_reader=calibration_data_reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,

        calibrate_method=calibrate_method,
    )

# ====================
# === Benchmarking ===
# ====================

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

def run_one(session, x):
    return session.run(
        None,
        {INPUT_NAME: x},
    )[0][0, 0]

def benchmark_latency(
    name,
    session_fp32,
    session_int8,
    inputs_filename,
    targets_filename,
    n_warmup=N_WARMUP,
    n_bench=N_BENCH
):
    """
    Mesure uniquement session.run().
    Les inputs sont déjà prêts.
    """

    generator = generatoror(
        inputs_filename,
        targets_filename,
        n_warmup,
    )
    
    # Warmup
    for x, _ in generator:
        run_one(session_int8, x)
        run_one(session_fp32, x)

    # Benchmark
    sessions = (session_int8, session_fp32)
    session_names = ("int8", "fp32")
    for session_idx in range(2):
        generator2 = generatoror(
            inputs_filename,
            targets_filename,
            n_bench,
        )
        session = sessions[session_idx]
        timings = np.empty(N_BENCH, dtype=np.float64)
        i=0
        for x, _ in generator2:
            t0 = time.perf_counter_ns()
            run_one(session, x)
            t1 = time.perf_counter_ns()
            timings[i] = t1 - t0
            i+=1

        # ns -> us
        timings /= 1000.0

        print()
        print(f"=== {name} {session_names[session_idx]} ===")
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
    n_bench=N_BENCH
):
    """
    Compare FP32 et INT8 sur exactement les mêmes positions.
    """

    generator = generatoror(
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
    for x, target in generator:
        targ = target*100
        fp32_predictions = run_one( session_fp32, x, )
        int8_predictions = run_one( session_int8, x, )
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

l_fp32onxx = ("nn/models/cnn/onnx/cnn_18_3232_16.onnx", "nn/models/cnn/onnx/cnn_18_323232_16.onnx", "nn/models/cnn/onnx/cnn_18_326432_16.onnx", "nn/models/cnn/onnx/cnn_18_3264646432_16.onnx")
l_preprocessed = ("nn/models/cnn/onnx/preprocessed/cnn_18_3232_16.onnx", "nn/models/cnn/onnx/preprocessed/cnn_18_323232_16.onnx", "nn/models/cnn/onnx/preprocessed/cnn_18_326432_16.onnx", "nn/models/cnn/onnx/preprocessed/cnn_18_3264646432_16.onnx")
l_int8onxx = ("nn/models/cnn/onnx/cnn_18_3232_16_int8.onnx", "nn/models/cnn/onnx/cnn_18_323232_16_int8.onnx", "nn/models/cnn/onnx/cnn_18_326432_16_int8.onnx", "nn/models/cnn/onnx/cnn_18_3264646432_16_int8.onnx")
model_names = ("18_3232_16", "18_323232_16", "18_326432_16", "18_3264646432_16")

def quantize_models(models_idx):
    for i in models_idx:
        preprocess_model(
            l_fp32onxx[i],
            l_preprocessed[i],
        )
        quantize_model(
            l_preprocessed[i],
            l_int8onxx[i],
            "nn/training-data/positions_tensors_10M.npy",
            "nn/training-data/evals_10M.npy",
            n_calibration_samples=100_000,
            calibrate_method=CalibrationMethod.MinMax
        )
        print(f"model {i} quantized")

def benchmark(models_idx):
    inputs_filename = "nn/training-data/positions_tensors_10M.npy"
    targets_filename = "nn/training-data/evals_10M.npy"
    for i in models_idx:
        fp32_session = create_session(l_fp32onxx[i], 1)
        int8_session = create_session(l_int8onxx[i], 1)
        benchmark_latency(model_names[i], fp32_session, int8_session, inputs_filename, targets_filename)
        benchmark_quality(model_names[i], fp32_session, int8_session, inputs_filename, targets_filename)

import onnx
from collections import Counter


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

    for node in model.graph.node:
        if node.name == "relu_DequantizeLinear":
            print(
                "FOUND:",
                node.op_type,
                "inputs =", list(node.input),
                "outputs =", list(node.output),
            )

# inspect_onnx("nn/models/cnn/onnx/cnn_18_323232_16.onnx")
# inspect_onnx("nn/models/cnn/onnx/cnn_18_323232_16_int8.onnx")

# quantize_models((0,1,2,3))
benchmark((0,1,2,3))
