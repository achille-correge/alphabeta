#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "types.h"
#include "nnue/nnue_eval.h"
#include "nnue/nnue_accumulator.h"
#include "nnue/nnue_ft.h"
#include "nnue/nnue_vnni.h"

#include "chess_logic.h"

void write_features(uint32_t features_w[32], uint32_t features_b[32], BoardState *board_s)
{
    int k=0;
    // Engine squares are rank*8 + 7 - file; training uses (7-rank)*8 + file
    // for white and rank*8 + file for black (nnue.py board_to_HalfKP_idx).
    int wking_loc = __builtin_ctzll(board_s->all_pieces_bb[0][KING]) ^ 63;
    int bking_loc = __builtin_ctzll(board_s->all_pieces_bb[1][KING]) ^ 7;
    for (int i = 7; i >= 0; i--)
    {
        for (int j = 7; j >= 0; j--)
        {
            Piece piece = board_s->board[i][j];
            if(piece.color != EMPTY_COLOR && piece.name != KING){
                features_w[k] = wking_loc * 640 + (2*piece.name+piece.color)*64 + (7-i) * 8+j ;
                features_b[k] = bking_loc * 640 + (2*piece.name+1-piece.color)*64 + i*8+j ;
                k++;
            }
        }
    }
}

/* Keep the exact HKP indexing and padding used by write_features(). */
#define NNUE_PADDING_FEATURE UINT32_C(40960)

static void check_ft(const NnueFeatureTransformer *ft)
{
    if (!ft || !ft->weights || !ft->bias ||
        ft->hidden_size != NNUE_FT_HIDDEN_SIZE)
    {
        fprintf(stderr, "[NNUE] fatal: a loaded 256-wide FT is required\n");
        abort();
    }
}

static uint32_t king_location(const BoardState *board_s, Color perspective)
{
    Bitboard king = board_s->all_pieces_bb[perspective][KING];
    if (!king || (king & (king - 1)))
    {
        fprintf(stderr, "[NNUE] fatal: expected exactly one king per side\n");
        abort();
    }
    // Engine squares are rank*8 + 7 - file (h1 = 0). Training (nnue.py
    // board_to_HalfKP_idx) uses (7-rank)*8 + file for white, rank*8 + file for black.
    return __builtin_ctzll(king) ^ (perspective == WHITE ? 63 : 7);
}

static uint32_t feature_index(uint32_t king, Color perspective,
                              Piece piece, Coords co)
{
    unsigned color = piece.color ^ perspective;
    unsigned row = perspective == WHITE ? 7 - co.x : co.x;
    uint32_t index = king * 640 + (2 * piece.name + color) * 64 + row * 8 + co.y;
    if (index >= NNUE_PADDING_FEATURE)
    {
        fprintf(stderr, "[NNUE] fatal: feature index %u out of range\n", index);
        abort();
    }
    return index;
}

static bool has_feature(Piece piece)
{
    return piece.color != EMPTY_COLOR && piece.name != KING;
}

static void refresh_perspective(const NnueFeatureTransformer *ft,
                                NnueAccumulator *cache, Color perspective)
{
    const BoardState *board_s = cache->position;
    float *acc = cache->values[perspective];
    uint32_t king = king_location(board_s, perspective);
    nnue_ft_init_accumulator(ft, acc);
    unsigned count = 0;
    for (int i = 7; i >= 0; --i)
        for (int j = 7; j >= 0; --j)
        {
            Piece piece = board_s->board[i][j];
            if (has_feature(piece))
            {
                nnue_ft_add_feature(ft, acc,
                    feature_index(king, perspective, piece, (Coords){i, j}));
                ++count;
            }
        }
    for (; count < 32; ++count)
        nnue_ft_add_feature(ft, acc, NNUE_PADDING_FEATURE);
}

static void update_perspective(const NnueFeatureTransformer *ft,
                               NnueAccumulator *cache, Color perspective)
{
    const float *removed[4], *added[4];
    unsigned nr = 0, na = 0;
    int padding_delta = 0;
    uint32_t king = king_location(cache->position, perspective);
    for (unsigned k = 0; k < cache->change_count; ++k)
    {
        const NnueFeatureChange *change = &cache->changes[k];
        Piece old = change->before, now = change->after;
        if (has_feature(old))
        {
            const float *w = nnue_ft_feature(ft,
                feature_index(king, perspective, old, change->co));
            if (w) removed[nr++] = w;
            ++padding_delta;
        }
        if (has_feature(now))
        {
            const float *w = nnue_ft_feature(ft,
                feature_index(king, perspective, now, change->co));
            if (w) added[na++] = w;
            --padding_delta;
        }
    }
    const float *padding = nnue_ft_feature(ft, NNUE_PADDING_FEATURE);
    if (padding_delta > 0 && padding) added[na++] = padding;
    else if (padding_delta < 0 && padding) removed[nr++] = padding;

    const float *parent = cache->parent->values[perspective];
    float *acc = cache->values[perspective];
    if (nr == 1 && na == 1)
    {
        const float *from = removed[0], *to = added[0];
        for (unsigned i = 0; i < NNUE_FT_HIDDEN_SIZE; ++i)
            acc[i] = parent[i] + (to[i] - from[i]);
    }
    else if (nr == 2 && na == 2)
    {
        const float *r0 = removed[0], *r1 = removed[1];
        const float *a0 = added[0], *a1 = added[1];
        for (unsigned i = 0; i < NNUE_FT_HIDDEN_SIZE; ++i)
            acc[i] = parent[i] + ((a0[i] - r0[i]) + (a1[i] - r1[i]));
    }
    else
    {
        memcpy(acc, parent, sizeof(cache->values[perspective]));
        for (unsigned k = 0; k < nr; ++k)
            for (unsigned i = 0; i < NNUE_FT_HIDDEN_SIZE; ++i)
                acc[i] -= removed[k][i];
        for (unsigned k = 0; k < na; ++k)
            for (unsigned i = 0; i < NNUE_FT_HIDDEN_SIZE; ++i)
                acc[i] += added[k][i];
    }
}

static void ensure_perspective(const NnueFeatureTransformer *ft,
                               NnueAccumulator *cache, Color perspective)
{
    uint8_t bit = 1u << perspective;
    if (cache->valid & bit)
        return;
    if (!cache->parent || (cache->refresh & bit))
        refresh_perspective(ft, cache, perspective);
    else
    {
        ensure_perspective(ft, cache->parent, perspective);
        update_perspective(ft, cache, perspective);
    }
    cache->valid |= bit;
}

void nnue_accumulator_ensure(const NnueFeatureTransformer *ft, BoardState *board_s)
{
    check_ft(ft);
    if (!board_s->nnue_accumulator)
        return;
    ensure_perspective(ft, board_s->nnue_accumulator, WHITE);
    ensure_perspective(ft, board_s->nnue_accumulator, BLACK);
}

void nnue_accumulator_bind_root(BoardState *board_s, NnueAccumulator *cache)
{
    // Leave the large float arrays untouched until first evaluation.
    cache->parent = NULL;
    cache->position = board_s;
    cache->change_count = 0;
    cache->valid = 0;
    cache->refresh = 0;
    board_s->nnue_accumulator = cache;
}

void nnue_prepare_child(BoardState *child, const BoardState *parent, Move move,
                        NnueAccumulator *cache)
{
    *child = *parent;
    if (move.init_co.x == -1 ||
        parent->board[move.init_co.x][move.init_co.y].name == EMPTY_PIECE)
    {
        move_piece(child, move);
        nnue_accumulator_bind_root(child, cache);
        return;
    }
    Piece moving = parent->board[move.init_co.x][move.init_co.y];
    Coords squares[4] = {move.init_co, move.dest_co};
    unsigned n = 2;
    if (moving.name == PAWN && move.init_co.y != move.dest_co.y &&
        parent->board[move.dest_co.x][move.dest_co.y].name == EMPTY_PIECE)
        squares[n++] = (Coords){move.init_co.x, move.dest_co.y};
    else if (moving.name == KING && move.init_co.y == 4 &&
             (move.dest_co.y == 6 || move.dest_co.y == 2))
    {
        squares[n++] = (Coords){move.dest_co.x, move.dest_co.y == 6 ? 7 : 0};
        squares[n++] = (Coords){move.dest_co.x, move.dest_co.y == 6 ? 5 : 3};
    }
    move_piece(child, move); // Existing implementation invalidates child's pointer.
    cache->parent = parent->nnue_accumulator;
    cache->position = child;
    cache->valid = 0;
    cache->refresh = moving.name == KING ? 1u << moving.color : 0;
    cache->change_count = 0;
    for (unsigned k = 0; k < n; ++k)
    {
        Coords co = squares[k];
        Piece before = parent->board[co.x][co.y];
        Piece after = child->board[co.x][co.y];
        if (before.name != after.name || before.color != after.color)
            cache->changes[cache->change_count++] = (NnueFeatureChange){co, before, after};
    }
    child->nnue_accumulator = cache;
}

BoardState *nnue_move_piece(const NnueFeatureTransformer *ft,
                          BoardState *board_s, Move move)
{
    (void)ft;
    return move_piece(board_s, move);
}

// Returns the evaluation from the side to move's point of view.
// The head expects the side to move's accumulator first, then the opponent's.
// Accumulators stay indexed by colour (values[WHITE], values[BLACK]).
Score nnue_eval(NnueVnniHead *head, NnueFeatureTransformer *ft, PositionList *board_history)
{
    BoardState *board_s = board_history->board_s;
    const Color stm = board_s->player;
    const Color nstm = stm ^ 1;
    NnueAccumulator *cache = board_s->nnue_accumulator;
    if (cache)
        nnue_accumulator_ensure(ft, board_s);
    else
    {
        // External callers need no new lifecycle: evaluate through a local cache.
        NnueAccumulator local;
        check_ft(ft);
        local.parent = NULL;
        local.position = board_s;
        local.valid = 0;
        local.refresh = 0;
        ensure_perspective(ft, &local, WHITE);
        ensure_perspective(ft, &local, BLACK);
        return (Score)nnue_vnni_eval(head, local.values[stm], local.values[nstm]);
    }
    return (Score)nnue_vnni_eval(head, cache->values[stm], cache->values[nstm]);
}
