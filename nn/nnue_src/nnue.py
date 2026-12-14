import numpy as np

# To read input
import chess
import chess.pgn

import re
import io
import zlib
import zstandard as zstd
import json
from pathlib import Path
import struct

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
    (chess.WHITE, chess.KNIGHT): 2,
    (chess.WHITE, chess.BISHOP): 4,
    (chess.WHITE, chess.ROOK):   6,
    (chess.WHITE, chess.QUEEN):  8,

    (chess.BLACK, chess.PAWN):   1,
    (chess.BLACK, chess.KNIGHT): 3,
    (chess.BLACK, chess.BISHOP): 5,
    (chess.BLACK, chess.ROOK):   7,
    (chess.BLACK, chess.QUEEN):  9,
}

NUM_FEATURES_HKP = 64 * 640
PAD_IDX_HKP = NUM_FEATURES_HKP

# Les index HalfKP vont de 0 à PAD_IDX_HKP = 40960 : ça tient dans un uint16
# (deux fois moins de place sur le disque qu'en int32).
INDEX_DTYPE = np.uint16
assert PAD_IDX_HKP <= np.iinfo(INDEX_DTYPE).max

SHUFFLE_RECORD_DTYPE = np.dtype([
    ("key_hi", np.uint64),
    ("key_lo", np.uint64),
    ("x", INDEX_DTYPE, (2, 32)),
    ("y", np.float32),
])

MAGIC = b"NNUEFT01"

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
        self.bias = nn.Parameter(torch.full((256,), 1.))

        self.hl2 = nn.Linear(512, 32)
        self.hl3 = nn.Linear(32,32)
        self.fc = nn.Linear(32, 1)

        # Important : init beaucoup plus petite du feature transformer
        # nn.init.normal_(self.ft.weight, mean=0.0, std=1.)
        # nn.init.normal_(self.hl2.weight, mean=0.0, std=0.01)
        # self.hl2.bias = nn.Parameter(torch.full((32,), 20.))
        # # normal_() a aussi modifié la ligne de padding, donc on la remet explicitement à zéro.
        # with torch.no_grad():
        #     self.ft.weight[self.padding_idx].zero_()

    def accumulator(self, indices):
        return (
            self.ft(indices).sum(dim=1)
            + self.bias
        )

    def forward(self, indices_stm, indices_nstm):
        # indices: (batch, 32), vue du trait (stm) puis vue de l'adversaire (nstm)
        # Sortie : évaluation du point de vue du joueur au trait
        x_stm = self.accumulator(indices_stm)       # -> (batch, 256)
        x_nstm = self.accumulator(indices_nstm)     # -> (batch, 256)
#
        x1 = F.relu(torch.cat((x_stm, x_nstm), dim=1))
        x2 = F.relu(self.hl2(x1))
        x3 = F.relu(self.hl3(x2))
        #x = torch.clamp(torch.cat((x_us, x_them), dim=1), 0, 100)    # x_us.x_them -> (batch, 256)
        #x = torch.clamp(self.hl2(x), 0, 100)                         # x           -> (batch, 32)
        #x = torch.clamp(self.hl3(x), 0, 100)                         # x           -> (batch, 32)
        
        #ft = torch.cat((x_us, x_them), dim=1)
#
        #x1 = torch.clamp(ft, 0, 100)
#
        #hl2 = self.hl2(x1)
        #x2 = torch.clamp(hl2, 0, 100)
#
        #hl3 = self.hl3(x2)
        #x3 = torch.clamp(hl3, 0, 100)
#
#        print(
#            "FT   <= 0:", (ft <= 0).float().mean().item() * 100,
#            "% >= 100:", (ft >= 100).float().mean().item() * 100
#        )
#        print(
#            "HL2  <= 0:", (hl2 <= 0).float().mean().item() * 100,
#            "% >= 100:", (hl2 >= 100).float().mean().item() * 100
#        )
#        print(
#            "HL3  <= 0:", (hl3 <= 0).float().mean().item() * 100,
#            "% >= 100:", (hl3 >= 100).float().mean().item() * 100
#        )
#        print("FT >= 100 :", (ft >= 100).float().mean().item())
#        print("HL2 >= 100:", (hl2 >= 100).float().mean().item())
#        print("HL3 >= 100:", (hl3 >= 100).float().mean().item())
        return self.fc(x3)
        
    def forward_accumulator(self, acc_stm, acc_nstm):
        x = torch.cat((acc_stm, acc_nstm), dim=1)

        x = F.relu(x)
        x = F.relu(self.hl2(x))
        x = F.relu(self.hl3(x))

        # x = torch.clamp(x, 0, 1)
        # x = torch.clamp(self.hl2(x), 0, 1)
        # x = torch.clamp(self.hl3(x), 0, 1)

        return self.fc(x)

class NnueAccumulatorHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, acc_stm, acc_nstm):
        return self.model.forward_accumulator(acc_stm, acc_nstm)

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
    Convertit un échiquier en liste d'index pour entrée HalfKP.

    Ligne 0 : vue du joueur au trait (stm), ligne 1 : vue de l'adversaire (nstm).
    La vue des noirs est retournée verticalement avec les couleurs inversées
    """
    x = np.full((2, 32), PAD_IDX_HKP, dtype=INDEX_DTYPE)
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
            channel_white_pov = PIECE_TO_CHANNEL_HKP[(piece.color, piece.piece_type)]
            channel_black_pov = PIECE_TO_CHANNEL_HKP[(not piece.color, piece.piece_type)]
            x1[i] = 640*wk_idx+channel_white_pov*64+(7 - row)*8+col
            x2[i] = 640*bk_idx+channel_black_pov*64+row*8+col
            i+=1
    if board.turn == chess.BLACK:
        x = x[::-1].copy()
    return x

def is_noisy(board, best_move):
    """
    Position pas "quiet" : en échec, ou le meilleur coup est une prise / promotion.
    L'éval statique ne voit pas la tactique que le score de Stockfish contient,
    Pour ça, le moteur n'appelle l'éval qu'au stand pat de la quiescence (positions calmes).
    Donc ces postions sont inutiles à l'entrainement, ne seront jamais vraiment évaluées et même au contraire bruitent l'entrainement
    Sans meilleur coup connu, on ne peut pas trancher : on la considère bruitée.
    """
    if best_move is None:
        return True
    return (
        board.is_check()
        or board.is_capture(best_move)
        or best_move.promotion is not None
    )

def mate_weight(mate_in, bonus=1.0, tau=6.0):
    n = np.abs(mate_in)
    return 1.0 + bonus * np.exp(-(n - 1) / tau)

def get_best_pv(evals, min_depth=20):
    """
    Retourne la première PV de la meilleure évaluation admissible.
    Meilleure eval = depth max, puis knodes max en tie-break.
    """
    best_eval = max(
        (e for e in evals if e.get("pvs")),
        key=lambda e: (
            e.get("depth", -1),
            e.get("knodes", -1),
        ),
        default=None,
    )
    if best_eval is None:
        return None
    if best_eval.get("depth", 0) < min_depth:
        return None

    return best_eval["pvs"][0]


def get_score_and_move(pv, board, mate_score_cp=900):
    """
    Retourne:
        score_cp : eval en centipawns
        best_move: chess.Move ou None
    """
    # Eval
    if "cp" in pv:
        score_cp = pv["cp"]
    elif "mate" in pv:
        score_cp = mate_score_cp if pv["mate"] > 0 else -mate_score_cp
        score_cp *= mate_weight(pv["mate"], 0.5)
    else:
        return None, None

    # Meilleur coup
    best_move = None
    line = pv.get("line")
    if line:
        first_uci = line.split(maxsplit=1)[0]
        try:
            best_move = board.parse_uci(first_uci)
        except ValueError:
            pass

    return score_cp, best_move

def print_filter_stats(stats):
    read = max(stats["read"], 1)
    print("=== Filtrage des positions ===")
    for key, value in stats.items():
        print(f"{key:15s}: {value:>13,} ({value / read * 100:6.2f}%)")

def extract_positions(
    jsonl_zst_file,
    max_positions=None,
    min_depth=20,
    mate_score_cp=2300,
    return_move=False,
    filter_noisy=True,
    mate_rate=0.2,
    max_abs_cp=100000,
):
    """
    Lit lichess_db_eval.jsonl.zst en streaming.

    Yield par défaut:
        X : HalfKP indexes, ligne 0 = vue du joueur au trait
        y : évaluation en centipions du point de vue du joueur au trait

    Si return_move=True:
        X, y, best_move

    Filtres (tous optionnels) :
        drop_mates   : retire les positions avec un score de mat
        filter_noisy : retire les positions en échec ou dont le meilleur coup
                       est une prise / promotion (voir is_noisy)
        max_abs_cp   : retire les positions avec |eval| > max_abs_cp (None = pas de limite)
    """

    dctx = zstd.ZstdDecompressor()

    # "read" compte les lignes lues, les autres clés pourquoi elles sont gardées / retirées
    stats = {
        "read": 0,
        "no_eval": 0,
        "low_depth": 0,
        "invalid_board": 0,
        "mate": 0,
        "noisy": 0,
        "abs_cp": 0,
        "kept": 0,
    }

    with open(jsonl_zst_file, "rb") as compressed:
        with dctx.stream_reader(compressed) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")
            for line in text_stream:
                stats["read"] += 1
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    stats["no_eval"] += 1
                    continue

                fen = data.get("fen")
                evals = data.get("evals")
                if not fen or not evals:
                    stats["no_eval"] += 1
                    continue

                # Choisit l'analyse pv de stockfish à utiliser
                pv = get_best_pv(evals, min_depth=min_depth)
                if pv is None:
                    stats["low_depth"] += 1
                    continue

                if "mate" in pv:
                    stats["mate"] += 1
                    if np.random.rand()>mate_rate:
                        continue

                # Retourne le meilleur score et coup de cette pv
                try:
                    board = chess.Board(fen)
                except ValueError:
                    stats["invalid_board"] += 1
                    continue
                if not board.is_valid():
                    stats["invalid_board"] += 1
                    continue
                score, best_move = get_score_and_move(pv, board, mate_score_cp=mate_score_cp)
                if score is None:
                    stats["no_eval"] += 1
                    continue

                if filter_noisy and is_noisy(board, best_move):
                    stats["noisy"] += 1
                    continue

                if max_abs_cp is not None and abs(score) > max_abs_cp:
                    stats["abs_cp"] += 1
                    continue

                # Lichess donne l'éval du point de vue des blancs
                if board.turn == chess.BLACK:
                    score = -score

                stats["kept"] += 1
                X = board_to_HalfKP_idx(board)

                if return_move:
                    yield X, score, best_move
                else:
                    yield X, score

                if (max_positions is not None) and stats["kept"] >= max_positions:
                    print_filter_stats(stats)
                    return

    print("Fin du fichier atteinte")
    print_filter_stats(stats)

def flush_chunk_to_buckets(chunk, n, bucket_files, rng):
    """
    Donne une clé aléatoire 128 bits à chaque position du chunk
    puis répartit les positions dans 256 buckets selon les
    8 bits de poids fort de la clé.
    """
    data = chunk[:n]

    # 128 bits aléatoires = 2 x uint64
    data["key_hi"] = rng.bit_generator.random_raw(n)
    data["key_lo"] = rng.bit_generator.random_raw(n)

    # Les 8 bits de poids fort choisissent le bucket 0..255
    bucket_ids = (
        data["key_hi"] >> np.uint64(56)
    ).astype(np.uint8)

    # Regrouper les écritures par bucket pour éviter
    # des milliers de petites écritures disque.
    order = np.argsort(bucket_ids, kind="stable")

    sorted_data = data[order]
    sorted_bucket_ids = bucket_ids[order]

    # Début de chaque groupe de bucket
    starts = np.flatnonzero(
        np.r_[True, sorted_bucket_ids[1:] != sorted_bucket_ids[:-1]]
    )

    ends = np.r_[starts[1:], len(sorted_data)]

    for start, end in zip(starts, ends):
        bucket = int(sorted_bucket_ids[start])

        sorted_data[start:end].tofile(
            bucket_files[bucket]
        )

def create_shuffle_buckets(
    pgn_file,
    tmp_dir,
    N,
    seed=42,
    chunk_size=100_000,
):
    """
    Lit les positions depuis extract_positions()
    et les distribue aléatoirement dans 256 fichiers temporaires.

    Retourne le nombre réel de positions écrites.
    """

    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # "wb" et non "ab" :
    # si on relance le preprocessing, on écrase les anciens buckets.
    bucket_files = [
        open(tmp_dir / f"bucket_{i:03d}.bin", "wb")
        for i in range(256)
    ]

    chunk = np.empty(
        chunk_size,
        dtype=SHUFFLE_RECORD_DTYPE
    )

    n_chunk = 0
    total = 0

    try:
        for tensor, score in extract_positions(
            pgn_file,
            max_positions=N
        ):
            chunk["x"][n_chunk] = tensor
            chunk["y"][n_chunk] = score

            n_chunk += 1
            total += 1

            if n_chunk == chunk_size:
                flush_chunk_to_buckets(
                    chunk,
                    n_chunk,
                    bucket_files,
                    rng
                )

                n_chunk = 0

            if total % 1_000_000 == 0:
                print(
                    f"Bucketisation: {total:,} / {N:,} "
                    f"({total / N * 100:.2f}%)"
                )

        # Dernier chunk incomplet
        if n_chunk > 0:
            flush_chunk_to_buckets(
                chunk,
                n_chunk,
                bucket_files,
                rng
            )
        print(f"{total} positions extracted")

    finally:
        for f in bucket_files:
            f.close()

    print(f"Bucketisation terminée : {total:,} positions")

    return total

def buckets_to_training_data(
    tmp_dir,
    input_file,
    target_file,
    N,
    delete_buckets=True,
):
    """
    Trie chacun des 256 buckets selon la clé aléatoire 128 bits,
    puis concatène les buckets dans les .npy définitifs.

    L'ordre final équivaut à un tri global par clé aléatoire.
    """

    tmp_dir = Path(tmp_dir)

    inputs = np.lib.format.open_memmap(
        input_file,
        mode="w+",
        dtype=INDEX_DTYPE,
        shape=(N, 2, 32)
    )

    targets = np.lib.format.open_memmap(
        target_file,
        mode="w+",
        dtype=np.float32,
        shape=(N,)
    )

    offset = 0

    for bucket_id in range(256):
        filename = tmp_dir / f"bucket_{bucket_id:03d}.bin"

        data = np.fromfile(
            filename,
            dtype=SHUFFLE_RECORD_DTYPE
        )

        n = len(data)

        if n == 0:
            if delete_buckets:
                filename.unlink()
            continue

        # np.lexsort :
        # dernière clé = clé principale
        #
        # donc :
        # key_hi en premier
        # key_lo en cas d'égalité
        order = np.lexsort((
            data["key_lo"],
            data["key_hi"],
        ))

        inputs[offset:offset+n] = data["x"][order]
        targets[offset:offset+n] = data["y"][order]

        offset += n

        inputs.flush()
        targets.flush()

        print(
            f"Bucket {bucket_id + 1}/256 : "
            f"{offset:,} / {N:,} "
            f"({offset / N * 100:.2f}%)"
        )

        # Une fois correctement copié dans le .npy,
        # le bucket ne sert plus à rien.
        if delete_buckets:
            filename.unlink()

    inputs.flush()
    targets.flush()

    del inputs
    del targets

    if offset != N:
        raise RuntimeError(
            f"Nombre de positions incorrect : "
            f"{offset:,} écrites au lieu de {N:,}"
        )

    print(f"Dataset randomisé terminé : {offset:,} positions")

# def preprocess_training_data(pgn_file, input_file, target_file, N):
#     inputs = np.lib.format.open_memmap(input_file, mode="w+", dtype=np.int32, shape=(N, 2, 32))
#     targets = np.lib.format.open_memmap(target_file, mode="w+", dtype=np.float32, shape=(N,))
#     i = 0
#     for tensor, score in extract_positions(pgn_file, max_positions=N):
#         inputs[i] = tensor
#         targets[i] = score
#         i += 1
#         if i % 100_000 == 0:
#             print(f"Processed: {i} / {N}, {round(i / N * 100, 2)}%")
#         # Force périodiquement l'écriture disque
#         if i % 1_000_000 == 0:
#             inputs.flush()
#             targets.flush()
# 
#     inputs.flush()
#     targets.flush()
# 
#     del inputs
#     del targets
# 
#     print(f"{i} positions written in file")

def preprocess_training_data(
    pgn_file,
    input_file,
    target_file,
    N,
    tmp_dir,
    seed=42,
):
    # Phase 1 :
    # Lichess -> HalfKP -> random key -> 256 buckets
    count = create_shuffle_buckets(
        pgn_file=pgn_file,
        tmp_dir=tmp_dir,
        N=N,
        seed=seed,
    )

    # Avec le filtrage, le fichier lichess peut contenir moins que N positions
    # gardées : on garde ce qu'on a. N n'est qu'une borne supérieure.
    if count != N:
        print(
            f"Attention : seulement {count:,} positions extraites "
            f"alors que {N:,} étaient demandées."
        )
    if count == 0:
        raise RuntimeError("Aucune position extraite")

    # Phase 2 :
    # buckets triés -> .npy définitifs
    buckets_to_training_data(
        tmp_dir=tmp_dir,
        input_file=input_file,
        target_file=target_file,
        N=count,
        delete_buckets=True,
    )

def export_model(input_model_filename, model, output_model_filename):
    model.load_state_dict(torch.load(
            input_model_filename,
            map_location="cpu",
            weights_only=True
        )["model_state_dict"])
    model.eval()
    dummy_stm = torch.randint(low=0, high=64*640+1, size=(1, 32), dtype=torch.int32)
    dummy_nstm = torch.randint(low=0, high=64*640+1, size=(1, 32), dtype=torch.int32)
    torch.onnx.export(
        model,
        (dummy_stm, dummy_nstm),
        output_model_filename,
        input_names=["indices_stm", "indices_nstm"],
        output_names=["output"],
        dynamo=True,
        optimize=True,
        verify=True,
    )
    print(f"{input_model_filename} exported to {output_model_filename}")

def export_nnue_accumulator_head(input_model_filename, model, output_model_filename):
    checkpoint = torch.load(
        input_model_filename,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    export_model = NnueAccumulatorHead(model)
    export_model.eval()
    dummy_acc_stm = torch.randn(1, 256, dtype=torch.float32)
    dummy_acc_nstm = torch.randn(1, 256, dtype=torch.float32)

    torch.onnx.export(
        export_model,
        (dummy_acc_stm, dummy_acc_nstm),
        output_model_filename,
        input_names=[
            "accumulator_stm",
            "accumulator_nstm",
        ],
        output_names=["evaluation"],
        dynamo=True,
        optimize=True,
        verify=True,
    )

    print(f"{input_model_filename} exported to {output_model_filename}")

def export_feature_transformer(input_model_filename, model, output_filename):
    checkpoint = torch.load(
        input_model_filename,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    weights = (model.ft.weight.detach().cpu().numpy().astype("<f4"))    # float32 little-endian
    bias = (model.bias.detach().cpu().numpy().astype("<f4"))
    num_features, hidden_size = weights.shape

    assert bias.shape == (hidden_size,)

    with open(output_filename, "wb") as f:
        # Magic
        f.write(MAGIC)

        # Header: uint32 little-endian
        f.write(
            struct.pack("<II", num_features, hidden_size)
        )

        # Poids contigus en row-major / C order
        f.write(weights.tobytes(order="C"))

        # Bias
        f.write(bias.tobytes(order="C"))

    print(f"Exported to {output_filename}")
    print(f"features    : {num_features}")
    print(f"hidden size : {hidden_size}")
    print(f"weights     : {weights.shape} {weights.dtype}")
    print(f"bias        : {bias.shape} {bias.dtype}")

HEAD_FP32_MAGIC = b"NNUEHF01"

def export_head_fp32(input_model_filename, model, output_filename):
    """
    Tête FP32 (hl2, hl3, fc) pour le moteur C (src/nnue/nnue_head_f32.c).

    Format little-endian :
      magic "NNUEHF01"
      uint32 dims[4] = 512, 32, 32, 1
      pour chaque couche : poids float32 transposés [in][out], puis biais float32 [out]

    Transposés pour que le moteur ajoute une ligne de 32 poids par entrée non nulle.
    """
    checkpoint = torch.load(
        input_model_filename,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    layers = (model.hl2, model.hl3, model.fc)
    dims = (layers[0].in_features,) + tuple(l.out_features for l in layers)
    assert dims == (512, 32, 32, 1), dims

    with open(output_filename, "wb") as f:
        f.write(HEAD_FP32_MAGIC)
        f.write(struct.pack("<4I", *dims))
        for layer in layers:
            w = layer.weight.detach().cpu().numpy().astype("<f4")   # (out, in)
            b = layer.bias.detach().cpu().numpy().astype("<f4")
            f.write(np.ascontiguousarray(w.T).tobytes(order="C"))   # (in, out)
            f.write(b.tobytes(order="C"))

    print(f"Exported FP32 head to {output_filename}, dims {dims}")

if __name__ == "__main__":
    # À lancer depuis la racine du repo : python nn/nnue_src/nnue.py
    # "preprocess" : lichess -> .npy (vue du trait, positions bruitées / mats retirées)
    # "export"     : .pt -> onnx complet, onnx de la tête, binaire du feature transformer
    MODE = "export"

    if MODE == "preprocess":
        preprocess_training_data(
            "nn/training-data/lichess_db_eval.jsonl.zst",
            "nn/training-data/idx_nnue_HalfKP_stm_v5.npy",
            "nn/training-data/evals_stm_v5.npy",
            400_000_000,  # borne supérieure, on garde ce que le fichier donne
            tmp_dir="nn/training-data/shuffle_tmp",
            seed=42,
        )

    elif MODE == "export":
        pt_models_fn = ("nn/models/nnue/nnue_768_128_32.pt", "nn/models/nnue/nnue_HKP_256_3232_v5.pt")
        models = (Nnue128(), Nnue256x2_HKP())
        onnx_models_fn = ("nn/models/nnue/onnx/nnue_768_128_32.onnx", "nn/models/nnue/onnx/nnue_HKP_256_3232_v5.onnx")
        onnx_models_hd_fn = ("nn/models/nnue/onnx/nnue_768_128_32_hd.onnx", "nn/models/nnue/onnx/nnue_HKP_256_3232_v5_hd.onnx")
        onnx_models_ft_acc_fn = (None, "nn/models/nnue/bin/ft_acc_HKP_256_3232_v5.bin")
        head_fp32_fn = (None, "nn/models/nnue/bin/head_f32_HKP_256_3232_v5.bin")
        for i in [1]:
            export_model(pt_models_fn[i], models[i], onnx_models_fn[i])
            export_nnue_accumulator_head(pt_models_fn[i], models[i], onnx_models_hd_fn[i])
            export_feature_transformer(pt_models_fn[i], models[i], onnx_models_ft_acc_fn[i])
            export_head_fp32(pt_models_fn[i], models[i], head_fp32_fn[i])

    else:
        raise ValueError(f"Unknown MODE: {MODE}")
