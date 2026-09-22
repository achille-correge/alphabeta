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
# 10 canaux
PIECE_TO_CHANNEL_HKP = {
    (chess.WHITE, chess.PAWN):   0,
    (chess.WHITE, chess.KNIGHT): 1,
    (chess.WHITE, chess.BISHOP): 2,
    (chess.WHITE, chess.ROOK):   3,
    (chess.WHITE, chess.QUEEN):  4,

    (chess.BLACK, chess.PAWN):   5,
    (chess.BLACK, chess.KNIGHT): 6,
    (chess.BLACK, chess.BISHOP): 7,
    (chess.BLACK, chess.ROOK):   8,
    (chess.BLACK, chess.QUEEN):  9,
}

NUM_FEATURES_HKP = 64 * 640
PAD_IDX_HKP = NUM_FEATURES_HKP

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

"""# Juste pour tester comment ça marche des archi différentes différentes, le vrai c'est après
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
        # exactement comme une couche couche 768 -> 128 (sauf que 0 est mis en indice, il faut plutôt une couche d'embedding avec un index de padding pour faire ça bien)

        x = torch.cat((x_us, x_them), dim=1)    # x_us.x_them -> (batch, 256)
        x = F.relu(self.hl2(x))                 # x           -> (batch, 32)

        return self.fc(x)
"""
# Vrai nnue sparse de bonhomme avec positions indexées par le roi. (HalfKP)
# Construit pour que les couches après la 1è puissent être exportées à part pour être
# utilisé avec un accumulateur en C.
# Il faut construire un truc spécifique pour exporter les poids et biais de la première couche pour créer l'accumulateur incrémental
class Nnue256x2_HKP(nn.Module):
    def __init__(self):
        super().__init__()

        self.num_features = NUM_FEATURES_HKP
        self.padding_idx = PAD_IDX_HKP

        self.ft = nn.Embedding(self.num_features + 1, 256, padding_idx=self.padding_idx)
        self.bias = nn.Parameter(torch.zeros(256))

        self.hl2 = nn.Linear(512, 32)
        self.hl3 = nn.Linear(32,32)
        self.fc = nn.Linear(32, 1)

    def accumulator(self, indices):
        return (
            self.ft(indices).sum(dim=1)
            + self.bias
        )

    def forward(self, indices_us, indices_them):
        # indices: (batch, 2*max_pieces=2*32)
        x_us = self.accumulator(indices_us)           # i_us   -> (batch, 256) (clamp c'est du relu borné)
        x_them = self.accumulator(indices_us)          # i_them -> (batch, 256)

        x = torch.clamp(torch.cat((x_us, x_them), dim=1), 0, 1)    # x_us.x_them -> (batch, 256)
        x = torch.clamp(self.hl2(x), 0, 1)                         # x           -> (batch, 32)
        x = torch.clamp(self.hl3(x), 0, 1)                         # x           -> (batch, 32)

        return self.fc(x)
        
    def forward_accumulator(self, acc_us, acc_them):
        x = torch.cat((acc_us, acc_them), dim=1)

        x = torch.clamp(x, 0, 1)
        x = torch.clamp(self.hl2(x), 0, 1)
        x = torch.clamp(self.hl3(x), 0, 1)

        return self.fc(x)

class NNUEExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, acc_us, acc_them):
        return self.model.forward_accumulator(acc_us, acc_them)

def board_to_tensor(board):
    """
    Convertit un échiquier en entrée NNUE basique (768 flat, fait de 6*2*8*8).
    """
    x = np.zeros((768), dtype=np.float32)

    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = PIECE_TO_CHANNEL[(piece.color, piece.piece_type)]
        x[channel*64+row*8+col] = 1.0

    return x

def board_to_HalfKP_idx(board):
    """
    Convertit un échiquier en liste d'index pour entrée HalfKP
    """
    x = np.full((2, 32), PAD_IDX_HKP, dtype=np.int32)
    x1 = x[0]
    x2 = x[1]
    white_king_square = board.king(chess.WHITE)
    wk_idx = (7-chess.square_rank(white_king_square))*8+chess.square_file(white_king_square)
    black_king_square = board.king(chess.BLACK)
    bk_idx = (chess.square_rank(black_king_square))*8+chess.square_file(black_king_square)
    i = 0
    for square, piece in board.piece_map().items():
        if piece.piece_type != chess.KING:
            row = chess.square_rank(square)
            col = chess.square_file(square)
            channel = PIECE_TO_CHANNEL_HKP[(piece.color, piece.piece_type)]
            x1[i] = 640*wk_idx+channel*64+(7 - row)*8+col
            x2[i] = 640*bk_idx+channel*64+row*8+col
        i+=1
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
    eval_re = re.compile(r"\[%eval\s+([^\]]+)\]")
    match = eval_re.search(comment)

    if match is None:
        return None

    value = match.group(1)

    # Mat
    if value.startswith("#"):
        mate = int(value[1:])
        return 100.0 if mate > 0 else -100.0

    return float(value)

def iter_pgn_games_with_eval(pgn_file):
    """
    Lit le fichier en brut et ne donne à python-chess
    que les parties contenant [%eval.
    """

    with open(pgn_file, "rb") as f:
        current = bytearray()

        for line in f:
            # Début d'une nouvelle partie
            if line.startswith(b"[Event ") and current:
                if b"[%eval " in current:
                    yield bytes(current)

                current.clear()

            current.extend(line)

        # Dernière partie
        if current and b"[%eval " in current:
            yield bytes(current)

def extract_positions(pgn_file, split=None, max_positions=None):
    """
    Générateur qui lit le PGN partie par partie
    sans charger toute la BDD en RAM.

    Yield:
        X : (8, 8, 18)
        y : évaluation en pions
    """
    count = 0

    for raw_game in iter_pgn_games_with_eval(pgn_file):

        game = chess.pgn.read_game(
            io.StringIO(raw_game.decode("utf-8"))
        )
        if game is None:
            break
        
        board = game.board()

        for node in game.mainline():
            comment = node.comment
            if "[%eval " not in comment:
                continue
            board.push(node.move)
            score = parse_eval(comment)
            if score is None:
                continue
            # if split is not None:
            #     if position_split(board) != split:
            #         continue

            count += 1
            yield board_to_HalfKP_idx(board), score
            if (max_positions is not None) and count >= max_positions:
                    return

def preprocess_training_data(pgn_file, input_file, target_file, N):
    inputs = np.zeros((N, 2, 32), dtype=np.int32)
    targets = np.zeros(N, dtype=np.float32)
    i=0
    for tensor, score in extract_positions(pgn_file, max_positions=N):
        inputs[i] = tensor
        targets[i] = score
        i+=1
        if i%100000 == 0:
            print(f"Processed: {i} / {N}, {round(i/N*100,2)}%")
    np.save(input_file, inputs)
    np.save(target_file, targets)
    print("files saved")

def count_positions_eval(filename):
    motif = b'{ [%eval'
    chunk_size = 1024 * 1024 * 1024  # 1 Gio
    occurrences = 0
    reste = b""
    with open(filename, "rb") as f:
        while chunk := f.read(chunk_size):
            data = reste + chunk
            occurrences += data.count(motif)
            reste = data[-(len(motif) - 1):]    # Conserve les derniers octets pour détecter un motif qui serait coupé entre deux blocs.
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


# count_positions_eval("nn/training-data/lichess_db_standard_rated_2018-06.pgn")

# preprocess_training_data(
#     "nn/training-data/lichess_db_standard_rated_2018-06.pgn",
#     "nn/training-data/idx_nnue_HalfKP_95M.npy",
#     "nn/training-data/evals_95M.npy",
#     95_000_000
# )

pt_models_fn = ("nn/models/nnue/nnue_768_128_32.pt", "nn/models/nnue/nnue_HKP_256_3232.pt")
models = (Nnue128(), Nnue256x2_HKP())
onnx_models_fn = ("nn/models/nnue/onnx/nnue_768_128_32.onnx", "nn/models/onnx/nnue_HKP_256_3232.onnx")
# for i in [1]:
#     export_model(pt_models_fn[i], models[i], onnx_models_fn[i])
