import time
import numpy as np
import torch

from cnn_eval import (
    Net3232,
    Net323232,
    Net326432,
    Net3264646432,
    extract_positions
)

FORCE_CPU = True
TESTED_NETS_IDX = (0,1,2,3)
N_EXAMPLES = 100
N_Q_RUNS = 500_000
N_WARMUP = 1_000
N_RUNS = 100_000

if FORCE_CPU:
    BATCH_SIZE = 1
else:
    BATCH_SIZE = 256


def naive_eval(x):
    values = [100, 300, 320, 500, 900]
    player = x[12][0][0]
    eval = 0
    for i in range(2):
        for j in range(5):
            eval += (-2*i+1)*np.count_nonzero(x[6*i+j])*values[j]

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


training_filename = "nn/training-data/lichess_db_standard_rated_2017-01.pgn"
inputs_filename = "nn/training-data/positions_tensors_10M.npy"
targets_filename = "nn/training-data/evals_10M.npy"

if FORCE_CPU:
    device = torch.device("cpu")
else:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"torch.cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

net0 = Net3232().to(device)
net1 = Net323232().to(device)
net2 = Net326432().to(device)
net3 = Net3264646432().to(device)
nets = (net0, net1, net2, net3)
nets_path = ("nn/models/cnn/cnn_18_3232_16.pt", "nn/models/cnn/cnn_18_323232_16.pt", "nn/models/cnn/cnn_18_326432_16.pt", "nn/models/cnn/cnn_18_3264646432_16.pt")


for i in TESTED_NETS_IDX:
    nets[i].load_state_dict(
        torch.load(
            nets_path[i],
            map_location=device,
            weights_only=True
        )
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
        for i, (position, real_score) in enumerate(generator0):
            npx = position.transpose(2,0,1)
            x = (
                torch.from_numpy(npx)
                .float()
                .unsqueeze(0)
                .to(device)
            )
            real_cp = real_score * 100.0
            line = f"{i:3d} | real: {real_cp:+8.0f} | "
            line += f"naive: {naive_eval(npx):+8.0f} | "
            for j in TESTED_NETS_IDX:
                line += f"pred{j}: {nets[j](x).item():+8.0f} | "
            line += "(cp)"
            print(line)


def qual_benchmark_naive():
    # Naive quality benchmark
    generator1 = np_generator(inputs_filename, targets_filename, N_Q_RUNS)

    total_abs_error = 0
    total_squared_sigmoid_error = 0
    nb_fake_eval = 0
    berrs = 0
    for i, (position, real_score) in enumerate(generator1):
        npx = position.transpose(2,0,1)
        prediction = naive_eval(npx)
        total_abs_error += np.absolute(real_score*100-prediction)
        total_squared_sigmoid_error += (sigmoid(real_score/4)-sigmoid(prediction/400))**2
        nb_fake_eval += int(np.sign(real_score)!=np.sign(prediction))
        berrs += int(big_error(real_score*100, prediction))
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

            for position, real_score in generator2:
                batch_positions.append(
                    torch.from_numpy(position).permute(2, 0, 1).float()
                )
                batch_scores.append(real_score)

                if len(batch_positions) == BATCH_SIZE:
                    x = torch.stack(batch_positions).to(device)

                    with torch.no_grad():
                        predictions = net(x).squeeze(-1).cpu().numpy()

                    real_scores = np.asarray(batch_scores)

                    total_abs_error += np.abs(real_scores * 100 - predictions).sum()
                    total_squared_sigmoid_error += (
                        sigmoid(real_scores / 4) - sigmoid(predictions / 400)
                    ).pow(2).sum()
                    nb_fake_eval += np.sum( np.sign(real_scores) != np.sign(predictions) )
                    berrs += sum(
                        big_error(rs * 100, pred)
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



def perf_benchmark():
    x = torch.randn(BATCH_SIZE, 18, 8, 8, dtype=torch.float32)

    for i in TESTED_NETS_IDX:
        net = nets[i]

        # Warmup
        with torch.inference_mode():
            for _ in range(int(N_WARMUP/batch_size)):
                net(x)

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