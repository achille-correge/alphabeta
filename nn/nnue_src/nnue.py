import numpy as np

# To read input
import chess
import chess.pgn
import re
import io
import zlib

# For model
import torch
import torch.nn as nn
import torch.nn.functional as F

# 12 canaux
PIECE_TO_CHANNEL = {
    (chess.WHITE, chess.PAWN):   0,
    (chess.WHITE, chess.KNIGHT): 1,
    (chess.WHITE, chess.BISHOP): 2,
    (chess.WHITE, chess.ROOK):   3,
    (chess.WHITE, chess.QUEEN):  4,
    (chess.WHITE, chess.KING):   5,

    (chess.BLACK, chess.PAWN):   6,
    (chess.BLACK, chess.KNIGHT): 7,
    (chess.BLACK, chess.BISHOP): 8,
    (chess.BLACK, chess.ROOK):   9,
    (chess.BLACK, chess.QUEEN): 10,
    (chess.BLACK, chess.KING):  11,
}

class Nnue128(nn.Module):
    def __init__(self):
        super(Nnue128, self).__init__()

        self.hl1 = nn.Linear(12*8*8, 128)
        self.hl2 = nn.Linear(128, 32)

        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        # x : (batch, 768)

        x = F.relu(self.hl1(x))   # x -> (batch, 128)
        x = F.relu(self.hl2(x))   # x -> (batch, 32)

        x = self.fc(x)              # -> (batch, 1)

        return x

class Nnue256(nn.Module):
    def __init__(self):
        super(Nnue256, self).__init__()

        self.hl1 = nn.Linear(12*8*8, 256)
        self.hl2 = nn.Linear(256, 32)

        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        # x : (batch, 768)

        x = F.relu(self.hl1(x))   # x -> (batch, 256)
        x = F.relu(self.hl2(x))   # x -> (batch, 32)

        x = self.fc(x)              # -> (batch, 1)

        return x

# Juste pour tester comment ça marche des archi différentes différents
class Nnue128x2(nn.Module):
    def __init__(self):
        super().__init__()

        self.hl1 = nn.Linear(12 * 8 * 8, 128)   # Couche partagée entre les deux perspectives
        self.hl2 = nn.Linear(256, 32)           # 128 vue joueur + 128 vue adversaire = 256
        self.fc = nn.Linear(32, 1)

    def forward(self, x_us, x_them):
        # x_us   : (batch, 768)
        # x_them : (batch, 768)
        us = F.relu(self.hl1(x_us))       # x_us   -> (batch, 128)
        them = F.relu(self.hl1(x_them))   # x_them -> (batch, 128) Même self.hl1 => mêmes poids

        x = torch.cat((us, them), dim=1)  # x_us.x_them -> (batch, 256)
        x = F.relu(self.hl2(x))           # x      -> (batch, 32)

        x = self.fc(x)                    # x      -> (batch, 1)

        return x

class Nnue128x2_sparse(nn.Module):
    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(768, 128) * 0.01)
        self.bias = nn.Parameter(torch.zeros(128))

        self.hl2 = nn.Linear(256, 32)
        self.fc = nn.Linear(32, 1)

    def forward(self, indices_us, indices_them):
        # indices: (batch, 2*max_pieces=2*32)
        x_us = F.relu(self.weight[indices_us].sum(dim=1) + self.bias)     # i_us   -> (batch, 128)
        x_them = F.relu(self.weight[indices_them].sum(dim=1) + self.bias) # i_them -> (batch, 128)
        #                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # exactement comme une couche couche 768 -> 128

        x = torch.cat((x_us, x_them), dim=1)    # x_us.x_them -> (batch, 256)
        x = F.relu(self.hl2(x))                 # x           -> (batch, 32)

        return self.fc(x)

# Vrai nnue sparse de bonhomme avec positions indexées par le roi
class Nnue128x2_sparse(nn.Module):
    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(64*768, 128) * 0.01)
        self.bias = nn.Parameter(torch.zeros(128))

        self.hl2 = nn.Linear(256, 32)
        self.fc = nn.Linear(32, 1)

    def forward(self, indices_us, indices_them):
        # indices: (batch, 2*max_pieces=2*32)
        x_us = F.relu(self.weight[indices_us].sum(dim=1) + self.bias)     # i_us   -> (batch, 128)
        x_them = F.relu(self.weight[indices_them].sum(dim=1) + self.bias) # i_them -> (batch, 128)
        #                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # exactement comme une couche couche 768 -> 128

        x = torch.cat((x_us, x_them), dim=1)    # x_us.x_them -> (batch, 256)
        x = F.relu(self.hl2(x))                 # x           -> (batch, 32)

        return self.fc(x)


def board_to_tensor(board):
    """
    Convertit un échiquier en entrée NNUE (768 flat, fait de 6*2*8*8).
    """
    x = np.zeros((768), dtype=np.float32)

    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = PIECE_TO_CHANNEL[(piece.color, piece.piece_type)]
        x[channel*64+row*8+col] = 1.0

    return x


def parse_eval(comment):
    """
    Extrait l'évaluation Lichess d'un commentaire PGN.

    Exemples:
      [%eval 0.64]  -> 0.64
      [%eval -5.02] -> -5.02
      [%eval #-16]  -> -100
      [%eval #12]   -> +100
    """
    match = re.search(r"\[%eval\s+([^\]]+)\]", comment)

    if match is None:
        return None

    value = match.group(1)

    # Mat
    if value.startswith("#"):
        mate = int(value[1:])
        return 100.0 if mate > 0 else -100.0

    return float(value)


def position_split(board):
    """
    Permet de split les positions entre différentes catégories aléatoirement
    """
    position_key = " ".join(board.fen().split()[:4])

    h = zlib.crc32(position_key.encode("utf-8")) % 100


    if h < 80:
        return "train"

    if h < 90:
        return "val"

    return "test"

def extract_positions(pgn_file, split=None, max_positions=None):
    """
    Générateur qui lit le PGN partie par partie
    sans charger toute la BDD en RAM.

    Yield:
        X : (8, 8, 18)
        y : évaluation en pions
    """
    count = 0

    with open(pgn_file, "r", encoding="utf-8") as f:

        while True:
            game = chess.pgn.read_game(f)

            if game is None:
                break

            board = game.board()

            for node in game.mainline():
                board.push(node.move)

                if split is not None:
                    if position_split(board) != split:
                        continue

                score = parse_eval(node.comment)
                if score is not None:
                    count += 1
                    yield board_to_tensor(board), score
                    if (max_positions is not None and count >= max_positions):
                        return

def preprocess_training_data(pgn_file, input_file, target_file, N):
    inputs = np.zeros((N, 768), dtype=np.float32)
    # targets = np.zeros(N, dtype=np.float32)
    i=0
    for tensor, score in extract_positions(pgn_file, max_positions=N):
        inputs[i] = tensor
        # targets[i] = score
        i+=1
        if i%100000 == 0:
            print(f"Processed: {i} / {N}, {round(i/N*100,2)}%")
    np.save(input_file, inputs)
    # np.save(target_file, targets)
    print("files saved")

def count_positions_eval():
    # 77 947 805
    motif = b'{ [%eval'
    filename = "nn/training-data/lichess_db_standard_rated_2017-01.pgn"
    with open(filename, "rb") as f:
        contenu = f.read()
    occurrences = contenu.count(motif)
    print(occurrences)

def export_model(input_model_filename, model, output_model_filename):
    model.load_state_dict(torch.load(
            input_model_filename,
            map_location="cpu",
            weights_only=True
        ))
    model.eval()
    dummy = torch.randn(1, 18, 8, 8, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        output_model_filename,
        input_names=["input"],
        output_names=["output"],
        dynamo=True,
        optimize=True,
        verify=True,
    )
    print(f"{input_model_filename} exported to {output_model_filename}")


# count_positions_eval()

# preprocess_training_data(
#     "nn/training-data/lichess_db_standard_rated_2017-01.pgn",
#     "nn/training-data/pos_nnue_tensors_10M.npy",
#     "nn/training-data/evals_10M.npy",
#     10_000_000
#     )

pt_models_fn = ("nn/models/nnue/nnue_768_128_32.pt", "nn/models/nnue/nnue_768_256_32.pt")
models = (Nnue128(), Nnue256())
onnx_models_fn = ("nn/models/nnue/onnx/nnue_768_128_32.onnx", "nn/models/onnx/nnue_768_256_32.onnx")
# for i in range(len(models)):
#     export_model(pt_models_fn[i], models[i], onnx_models_fn[i])
