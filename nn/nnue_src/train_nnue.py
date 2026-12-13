from nnue import (
    Nnue128,
    Nnue256x2_HKP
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
        x = torch.from_numpy(self.X[idx].copy()).long()
        y = torch.tensor([self.y[idx]], dtype=torch.float32)

        return x, y

class CyclicWindowDataset(Dataset):
    def __init__(self, dataset, start, size):
        self.dataset = dataset
        self.start = start
        self.size = min(size, len(dataset))

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        real_idx = (self.start + idx) % len(self.dataset)
        return self.dataset[real_idx]

def dataset_loader(input_file, target_file, n_train=None, n_val=None, block_size=5*2048, seed=42):
    dataset = MyDataset(input_file, target_file)

    n_total = n_train + n_val

    if n_total > len(dataset) // block_size * block_size:
        raise ValueError(f"Requested {n_total:,} positions but dataset contains only {len(dataset):,}")
    if n_total % block_size != 0:
        raise ValueError("n_train + n_val must currently be divisible by block_size")
    if n_train % block_size != 0 or n_val % block_size != 0:
        raise ValueError("n_train and n_val must currently be divisible by block_size" )

    n_blocks_total = len(dataset) // block_size
    n_val_blocks = n_val // block_size
    n_train_blacks = n_train // block_size

    train_dataset = Subset(dataset, range(n_train))
    val_dataset = Subset(dataset, range(n_train, n_train+n_val))

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    return train_dataset, val_loader

def train_epoch(net, loader, optimizer, criterion, device, n_positions, is_double_pov):
    net.train()

    total_loss = 0.0
    total_n = 0

    batch_count = 0
    running_loss = 0.
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        indices_stm = inputs[:, 0, :]
        indices_nstm = inputs[:, 1, :]

        optimizer.zero_grad(set_to_none=True)
        predictions = net(indices_stm, indices_nstm)

        pred_wdl = torch.sigmoid(predictions / CP_SCALE)
        target_wdl = torch.sigmoid(targets / CP_SCALE)
        loss = criterion(pred_wdl, target_wdl)
        
        loss.backward()
        optimizer.step()
        n = inputs.shape[0]
        total_loss += loss.item() * n
        total_n += n

        batch_count += 1
        running_loss += loss.item()

        if batch_count%N_BATCH_PRINT == 0:
            print(f"Batch: {batch_count} (pos: {batch_count*BATCH_SIZE} / {EPOCH_SIZE}, {round(batch_count*BATCH_SIZE*100/EPOCH_SIZE, 2)}%), Loss: {running_loss/N_BATCH_PRINT:.6f}")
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
            indices_stm = inputs[:, 0, :]
            indices_nstm = inputs[:, 1, :]

            predictions = net(indices_stm, indices_nstm)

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

            #if total_n == 0:
            #    print("TARGET SIGNS")
            #    print("positive:", (targets > 0).float().mean().item())
            #    print("negative:", (targets < 0).float().mean().item())
            #    print("zero    :", (targets == 0).float().mean().item())
#
            #    print("PRED")
            #    print("mean:", predictions.mean().item())
            #    print("std :", predictions.std().item())
            #    print("min :", predictions.min().item())
            #    print("max :", predictions.max().item())
            #    print("positive:", (predictions > 0).float().mean().item())
            total_n += n

    return {
        "loss": total_loss / total_n,
        "mae": total_mae / total_n,
        "errors_rate": total_errors / total_n,
        "berrors_r": total_big_errors / total_n
    }

def load_nn(netfile, net, optimizer, scheduler, start_epoch):
    best_val_loss = np.inf
    if os.path.exists(netfile):
        print(f"Loading net: {netfile}")
        checkpoint = torch.load(netfile, map_location=device, weights_only=True)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        print(f"Resuming at epoch {start_epoch}, best val={best_val_loss:.6f}, lr={optimizer.param_groups[0]['lr']:.2e}")
    else:
        print(f"No net is stored at path {netfile}")
    
    return start_epoch, best_val_loss


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print(f"torch.cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

INPUT_FILENALE = "nn/training-data/idx_nnue_HalfKP_stm_v5.npy"
TARGET_FILENAME = "nn/training-data/evals_stm_v5.npy"

EPOCH_SIZE = 30_000_000  # Pseudo epoch size for cool printing purposes
BATCH_SIZE = 8192
BLOCK_SIZE = 5*BATCH_SIZE
N_BATCH_PRINT = (100_000_000 // BATCH_SIZE)

# Le nombre de positions dépend du filtrage au preprocessing : on le lit dans le fichier
N_TOTAL = len(np.load(TARGET_FILENAME, mmap_mode="r"))
N_VAL   = 3_000_000
N_VAL -= N_VAL % BLOCK_SIZE
N_TRAIN = (N_TOTAL - N_VAL) - (N_TOTAL - N_VAL) % BLOCK_SIZE
print(f"dataset: {N_TOTAL:,} positions, train={N_TRAIN:,}, val={N_VAL:,}")

# LR : décroissance cosinus de START_LR à MIN_LR sur EPOCHS pseudo-epochs
START_LR = 4e-3
MIN_LR = 1e-5

START_EPOCH_COUNT = 0
EPOCHS = 120 #nombre de pseudo-epochs

MODELS_TO_TRAIN_IDX = [1]

SEED=42
torch.manual_seed(SEED)
np.random.seed(SEED)


net0 = Nnue128().to(device)
net1 = Nnue256x2_HKP().to(device)

criterion = nn.MSELoss()
CP_SCALE = 400.0



best_val_loss = float("inf")

nets = (net0, net1)
names = ("nnue_768_128_32.pt", "nnue_HKP_256_3232_v5.pt")

train_dataset, val_loader = dataset_loader(
    INPUT_FILENALE,
    TARGET_FILENAME,
    n_train=N_TRAIN, n_val=N_VAL,
    block_size=BLOCK_SIZE,
    seed=SEED
)

for i in MODELS_TO_TRAIN_IDX:
    net = nets[i]
    name = names[i]

    optimizer = torch.optim.AdamW(net.parameters(), lr=START_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=MIN_LR,
    )

    start_epoch = START_EPOCH_COUNT
    start_epoch, best_val_loss = load_nn(f"nn/models/nnue/{name}", net, optimizer, scheduler, start_epoch=start_epoch)

    for epoch in range(start_epoch, EPOCHS):
        start = (epoch * EPOCH_SIZE) % len(train_dataset)
        # print(start)
        epoch_dataset = CyclicWindowDataset(
            train_dataset,
            start=start,
            size=EPOCH_SIZE
        )
        train_loader = DataLoader(
            epoch_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,
            pin_memory=torch.cuda.is_available()
        )

        train_loss = train_epoch(net, train_loader, optimizer, criterion, device, N_TRAIN, False)
        val = evaluate(net, val_loader, "val", criterion, device, N_VAL)
        lr = optimizer.param_groups[0]["lr"]

        print(
#            "\n=== Evaluation ===\n"
            f"epoch {epoch:2d} | "
            f"train={train_loss:.6f} | "
            f"val={val['loss']:.6f} | "
            f"mae={val['mae']:.6f} | "
            f"err={val['errors_rate']*100:.3f}% | "
            f"berr={val['berrors_r']*100:.3f}% | "
            f"lr={lr:.2e}"
        )

        scheduler.step()

        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,},
                f"nn/models/nnue/{name}"
            )
            # print("The new model is better than the previous one")
        # print()
