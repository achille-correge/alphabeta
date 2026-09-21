from cnn_eval import (
    Net3232,
    Net323232,
    Net326432,
    Net3264646432,
    extract_positions
)
import torch
import torch.optim
import torch.nn as nn
from torch.utils.data import Dataset, Subset, random_split, DataLoader

import numpy as np
import os

def big_error(a, b):
    x = min(np.abs(a),np.abs(b))
    y = max(np.abs(a),np.abs(b))
    return (np.sign(a) != np.sign(b) and np.abs(a-b) >= 200) or ((y >= 4*x) and y >= 200 and x <= 200)

class MyDataset(Dataset):
    def __init__(self, x_path, y_path):
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx].copy())
        x = x.permute(2,0,1)
        y = torch.tensor([self.y[idx]*100], dtype=torch.float32)

        return x, y

def limit_dataset(dataset, max_size=None):
    if max_size is None:
        return dataset

    return Subset(
        dataset,
        range(min(max_size, len(dataset)))
    )

def loaders(
        input_file, target_file,
        split1=90, split2=10,
        max_train_size = None, max_val_size = None):

    # X=np.load(input_file)
    # print(X.shape)
    dataset = MyDataset(input_file, target_file)
    n = len(dataset)
    n_train = int(split1/100 * n)
    n_val = int(split2/100 * n)
    n_test = n-n_train-n_val

    generator = torch.Generator().manual_seed(42)

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=generator
    )

    train_dataset = limit_dataset(train_dataset, max_train_size)
    val_dataset = limit_dataset(dataset, max_val_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


def train_epoch(net, loader, optimizer, criterion, device, n_positions):
    net.train()

    total_loss = 0.0
    total_n = 0

    batch_count = 0
    running_loss = 0.
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = net(inputs)

        pred_wdl = torch.sigmoid(predictions / CP_SCALE)
        target_wdl = torch.sigmoid(targets / CP_SCALE)
        loss = criterion(pred_wdl, target_wdl)
        
        loss.backward()
        optimizer.step()
        n = inputs.shape[0]
        total_loss += loss.item() * n
        total_n += n

        n_batch_print = 400000
        batch_count += 1
        running_loss += loss.item()

        if batch_count%n_batch_print == 0:
            print(f"Batch: {batch_count} (pos: {batch_count*256} / {n_positions}, {round(batch_count*25600/n_positions, 2)}%), Loss: {running_loss/n_batch_print:.6f}")
            running_loss = 0.

    return total_loss / total_n

def evaluate(net, loader, split, criterion, device, n_positions):
    net.eval()

    total_loss = 0.0
    total_mae = 0.0
    total_errors = 0
    total_big_errors = 0
    total_n = 0

    with torch.inference_mode():

        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            predictions = net(inputs)

            pred_wdl = torch.sigmoid(predictions / CP_SCALE)
            target_wdl = torch.sigmoid(targets / CP_SCALE)
            loss = criterion(pred_wdl, target_wdl)

            n = inputs.shape[0]
            total_loss += loss.item() * n
            total_mae += (
                predictions - targets
            ).abs().sum().item()
            rs, pred = targets.squeeze(-1).cpu().numpy(), predictions.squeeze(-1).cpu().numpy()
            total_errors += np.sum( np.sign(rs) != np.sign(pred) )
            total_big_errors += sum( big_error(i, j) for i, j in zip(rs, pred) )

            total_n += n

    return {
        "loss": total_loss / total_n,
        "mae": total_mae / total_n,
        "errors_rate": total_errors / total_n,
        "berrors_r": total_big_errors / total_n
    }

def load_nn(netfile, net):
    if os.path.exists(netfile):
        print(f"Loading net: {netfile}")
        net.load_state_dict(torch.load(netfile, weights_only=True))
    else:
        print(f"No net is stored at path {netfile}")
    
    return net


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print(f"torch.cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

filename = "nn/training-data/lichess_db_standard_rated_2017-01.pgn"

N_TRAIN = 9_000_000
N_VAL   = 1_000_000

EPOCHS = 10

MODELS_TO_TRAIN_IDX = [1,3]

torch.manual_seed(42)
np.random.seed(42)


net0 = Net3232().to(device)
net1 = Net323232().to(device)
net2 = Net326432().to(device)
net3 = Net3264646432().to(device)

criterion = nn.MSELoss()
CP_SCALE = 400.0



best_val_loss = float("inf")

nets = (net0, net1, net2, net3)
names = ("cnn_18_3232_16.pt", "cnn_18_323232_16.pt", "cnn_18_326432_16.pt", "cnn_18_3264646432_16.pt")

train_loader, val_loader = loaders(
    "nn/training-data/positions_tensors_10M.npy",
    "nn/training-data/evals_10M.npy",
    split1=90, split2=10,
    max_train_size=N_TRAIN, max_val_size=N_VAL
)

for i in MODELS_TO_TRAIN_IDX:
    net = nets[i]
    name = names[i]

    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    net = load_nn(f"nn/models/cnn/{name}", net)
    best_val_loss = np.inf

    for epoch in range(0, EPOCHS):

        train_loss = train_epoch(net, train_loader, optimizer, criterion, device, N_TRAIN)
        val = evaluate(net, val_loader, "val", criterion, device, N_VAL)
        lr = optimizer.param_groups[0]["lr"]

        print(
            "\n=== Evaluation ===\n"
            f"epoch {epoch:2d} | "
            f"train={train_loss:.6f} | "
            f"val={val['loss']:.6f} | "
            f"mae={val['mae']:.6f} | "
            f"err={val['errors_rate']*100:.3f}% | "
            f"berr={val['berrors_r']*100:.3f}% | "
            f"lr={lr:.2e}"
        )

        scheduler.step(val["loss"])

        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            torch.save(
                net.state_dict(),
                f"nn/models/cnn/{name}"
            )
            print("The new model is better than the previous one")
        print()
