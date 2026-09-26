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

class Net3232(nn.Module):
    def __init__(self):
        super(Net3232, self).__init__()

        self.conv1 = nn.Conv2d(18, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 16, kernel_size=3, padding=1)

        self.fc = nn.Linear(16 * 8 * 8, 1)

    def forward(self, x):
        # x : (batch, 18, 8, 8)

        x = F.relu(self.conv1(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv2(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv3(x))   # -> (batch, 16, 8, 8)

        x = torch.flatten(x, 1)     # -> (batch, 16*8*8)
        x = self.fc(x)              # -> (batch, 1)

        return x


class Net323232(nn.Module):
    def __init__(self):
        super(Net323232, self).__init__()

        self.conv1 = nn.Conv2d(18, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 16, kernel_size=3, padding=1)

        self.fc = nn.Linear(16 * 8 * 8, 1)

    def forward(self, x):
        # x : (batch, 18, 8, 8)

        x = F.relu(self.conv1(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv2(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv3(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv4(x))   # -> (batch, 16, 8, 8)

        x = torch.flatten(x, 1)     # -> (batch, 16*8*8)
        x = self.fc(x)              # -> (batch, 1)

        return x


class Net326432(nn.Module):
    def __init__(self):
        super(Net326432, self).__init__()

        self.conv1 = nn.Conv2d(18, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 16, kernel_size=3, padding=1)

        self.fc = nn.Linear(16 * 8 * 8, 1)

    def forward(self, x):
        # x : (batch, 18, 8, 8)

        x = F.relu(self.conv1(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv2(x))   # -> (batch, 64, 8, 8)
        x = F.relu(self.conv3(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv4(x))   # -> (batch, 16, 8, 8)

        x = torch.flatten(x, 1)     # -> (batch, 16*8*8)
        x = self.fc(x)              # -> (batch, 1)

        return x

class Net3264646432(nn.Module):
    def __init__(self):
        super(Net3264646432, self).__init__()

        self.conv1 = nn.Conv2d(18, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(32, 16, kernel_size=3, padding=1)

        self.fc = nn.Linear(16 * 8 * 8, 1)

    def forward(self, x):
        # x : (batch, 18, 8, 8)

        x = F.relu(self.conv1(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv2(x))   # -> (batch, 64, 8, 8)
        x = F.relu(self.conv3(x))   # -> (batch, 64, 8, 8)
        x = F.relu(self.conv4(x))   # -> (batch, 64, 8, 8)
        x = F.relu(self.conv5(x))   # -> (batch, 32, 8, 8)
        x = F.relu(self.conv6(x))   # -> (batch, 16, 8, 8)

        x = torch.flatten(x, 1)     # -> (batch, 16*8*8)
        x = self.fc(x)              # -> (batch, 1)

        return x


def board_to_tensor(board):
    """
    Convertit un échiquier en tenseur (8, 8, 18).
    """
    x = np.zeros((8, 8, 18), dtype=np.float32)

    # 12 plans pour pièces
    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = PIECE_TO_CHANNEL[(piece.color, piece.piece_type)]
        x[row, col, channel] = 1.0

    # 12 : side to move
    if board.turn == chess.WHITE:
        x[:, :, 12] = 1.0

    # 13-16 : droits de roque
    if board.has_kingside_castling_rights(chess.WHITE):
        x[:, :, 13] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        x[:, :, 14] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        x[:, :, 15] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        x[:, :, 16] = 1.0

    # 17 : case en-passant
    if board.ep_square is not None:
        row = 7 - chess.square_rank(board.ep_square)
        col = chess.square_file(board.ep_square)

        x[row, col, 17] = 1.0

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
    inputs = np.zeros((N, 8, 8, 18), dtype=np.float32)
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


# count_positions_eval()

# preprocess_training_data(
#     "nn/training-data/lichess_db_standard_rated_2017-01.pgn",
#     "nn/training-data/positions_tensors_10M.npy",
#     "nn/training-data/evals_10M.npy",
#     10_000_000
#     )

pt_models_fn = ("nn/models/cnn/cnn_18_3232_16.pt", "nn/models/cnn/cnn_18_323232_16.pt", "nn/models/cnn/cnn_18_326432_16.pt", "nn/models/cnn/cnn_18_3264646432_16.pt")
models = (Net3232(), Net323232(), Net326432(), Net3264646432())
onnx_models_fn = ("nn/models/cnn/onnx/cnn_18_3232_16.onnx", "nn/models/cnn/onnx/cnn_18_323232_16.onnx", "nn/models/cnn/onnx/cnn_18_326432_16.onnx", "nn/models/cnn/onnx/cnn_18_3264646432_16.onnx")
# for i in range(len(models)):
#     export_model(pt_models_fn[i], models[i], onnx_models_fn[i])
