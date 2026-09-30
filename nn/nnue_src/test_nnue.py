import time
import numpy as np
import torch

from nnue import (
    Nnue128,
    Nnue256x2_HKP
)

FORCE_CPU = True
TESTED_NETS_IDX = (1,)
N_EXAMPLES = 100
N_Q_RUNS = 2_000_000
N_WARMUP = 1_000
N_RUNS = 100_000

if FORCE_CPU:
    BATCH_SIZE = 1
else:
    BATCH_SIZE = 256



def naive_eval(x_w):
    values = [100, 300, 320, 500, 900]
    eval = 0
    for i in range(32):
        if x_w[i] == 64 * 640:
            continue
        piece = (x_w[i]//64) % 10
        piece_type = piece // 2
        piece_color = piece % 2
        eval += (-2*piece_color+1) * values[piece_type]
    return eval

def sigmoid(x):
    return torch.sigmoid(torch.tensor(x))

def big_error(a, b):
    x = min(np.abs(a),np.abs(b))
    y = max(np.abs(a),np.abs(b))
    return (np.sign(a) != np.sign(b) and np.abs(a-b) >= 200) or ((y >= 4*x) and y >= 200 and x <= 200)

# test big errors
# print("test big errors")
# test_values = [(-50, 130), (1, 199), (199,1), (50,200), (200,50), (-112, 152), (50,200), (100, 403), (-403, -100), (602, 75), (202, 1000)]
# for a,b in test_values:
#     print(f"{a}, {b}: {big_error(a,b)}")

# === QUALITY BENCHMARK NAIVE ===
# runs:       100000
# mae:        987 cp
# loss:       0.0240
# nb errors:  44,831%

#  === INFERENCE QUALITY BENCHMARK NAIVE on 350M evals file ===
# runs:    2000000
# mae:     507 cp
# loss:    0.0356
# errors:  49.035%
# berrs:   25.998%



inputs_filename = "nn/training-data/idx_nnue_HalfKP_350M_shuffled.npy"
targets_filename = "nn/training-data/evals_350M_shuffled.npy"

if FORCE_CPU:
    device = torch.device("cpu")
else:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"torch.cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

net0 = Nnue128().to(device)
net1 = Nnue256x2_HKP().to(device)
nets = (net0, net1)
nets_path = ("nn/models/nnue/nnue_768_128_32.pt", "nn/models/nnue/nnue_HKP_256_3232_v2.pt")

for i in TESTED_NETS_IDX:
    nets[i].load_state_dict(
        torch.load(
            nets_path[i],
            map_location=device,
            weights_only=True
        )["model_state_dict"]
    )
    nets[i].eval()

def np_generator(input_file, target_file, max_positions):
    inputs = np.load(input_file, mmap_mode='r')
    targets = np.load(target_file, mmap_mode='r')
    for i in range(max_positions):
        yield inputs[i].copy(), targets[i].copy()

def test_examples():
    generator0 = np_generator(inputs_filename, targets_filename, N_EXAMPLES)

    print("=== Examples tests ===")
    with torch.inference_mode():
        for i, (indices, real_score) in enumerate(generator0):
            x = torch.from_numpy(indices).long()
            (indices_w, indices_b) = (x[0].unsqueeze(1).permute(1,0), x[1].unsqueeze(1).permute(1,0))
            real_cp = real_score
            line = f"{i:3d} | real: {real_cp:+8.0f} | "
            line += f"naive: {naive_eval(indices[0]):+8.0f} | "
            for j in TESTED_NETS_IDX:
                line += f"pred{j}: {nets[j](indices_w, indices_b).item():+8.0f} | "
            line += "(cp)"
            print(line)


def qual_benchmark_naive():
    # Naive quality benchmark
    generator = np_generator(inputs_filename, targets_filename, N_Q_RUNS)
    total_abs_error = 0
    total_squared_sigmoid_error = 0
    nb_fake_eval = 0
    berrs = 0
    for i, (indices, real_score) in enumerate(generator):
        prediction = naive_eval(indices[0])
        total_abs_error += np.absolute(real_score-prediction)
        total_squared_sigmoid_error += (sigmoid(real_score/400)-sigmoid(prediction/400))**2
        nb_fake_eval += int(np.sign(real_score)!=np.sign(prediction))
        berrs += int(big_error(real_score, prediction))
    mae = total_abs_error / N_Q_RUNS
    loss = total_squared_sigmoid_error / N_Q_RUNS

    print()
    print(f"=== INFERENCE QUALITY BENCHMARK NAIVE ===")
    print(f"runs:    {N_Q_RUNS}")
    print(f"mae:     {mae:,.0f} cp")
    print(f"loss:    {loss:.4f}")
    print(f"errors:  {nb_fake_eval / N_Q_RUNS *100:,.3f}%")
    print(f"berrs:   {berrs / N_Q_RUNS *100:,.3f}%")


def qual_benchmark_nets():
    for i in TESTED_NETS_IDX:
        net = nets[i]
        total_abs_error = 0
        total_squared_sigmoid_error = 0
        nb_fake_eval = 0
        berrs = 0

        generator2 = np_generator(inputs_filename, targets_filename, N_Q_RUNS)

        # Benchmark
        with torch.inference_mode():
            batch_positions = []
            batch_scores = []

            for indices, real_score in generator2:
                batch_positions.append(
                    torch.from_numpy(indices).long()
                )
                batch_scores.append(real_score)

                if len(batch_positions) == BATCH_SIZE:
                    x = torch.stack(batch_positions).to(device)
                    x_w = x[:, 0, :]
                    x_b = x[:, 1, :]

                    with torch.no_grad():
                        predictions = net(x_w, x_b).squeeze(-1).cpu().numpy()

                    real_scores = np.asarray(batch_scores)

                    total_abs_error += np.abs(real_scores - predictions).sum()
                    total_squared_sigmoid_error += (
                        sigmoid(real_scores / 400) - sigmoid(predictions / 400)
                    ).pow(2).sum()
                    nb_fake_eval += np.sum( np.sign(real_scores) != np.sign(predictions) )
                    berrs += sum(
                        big_error(rs, pred)
                        for rs, pred in zip(real_scores, predictions)
                    )

                    batch_positions.clear()
                    batch_scores.clear()

        loss = total_squared_sigmoid_error / N_Q_RUNS
        mae = total_abs_error / N_Q_RUNS

        print()
        print(f"=== INFERENCE QUALITY BENCHMARK {i} ===")
        print(f"runs:    {N_Q_RUNS}")
        print(f"mae:     {mae:,.0f} cp")
        print(f"loss:    {loss:.4f}")
        print(f"errors:  {nb_fake_eval / N_Q_RUNS *100:,.3f}%")
        print(f"berrs:   {berrs / N_Q_RUNS *100:,.3f}%")

# quality_benchmark()

def perf_benchmark():
    x_w = 0
    x_b = 0

    for i in TESTED_NETS_IDX:
        net = nets[i]

        # Warmup
        with torch.inference_mode():
            for _ in range(int(N_WARMUP/batch_size)):
                net(x_w, x_b)

        # Benchmark
        with torch.inference_mode():

            start = time.perf_counter_ns()

            for _ in range(int(N_RUNS/batch_size)):
                prediction = net(x)

            end = time.perf_counter_ns()


        total_ns = end - start

        ns_per_eval = total_ns / N_RUNS
        us_per_eval = ns_per_eval / 1_000

        evals_per_second = 1e9 / ns_per_eval


        print()
        print(f"=== INFERENCE PERFORMANCE BENCHMARK {i} ===")
        print(f"runs:        {N_RUNS}")
        print(f"time/eval:   {us_per_eval:.3f} us")
        print(f"evals/sec:   {evals_per_second:,.0f}")

# test_examples()
qual_benchmark_naive()
qual_benchmark_nets()
# perf_benchmark()