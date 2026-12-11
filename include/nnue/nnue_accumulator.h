#ifndef NNUE_ACCUMULATOR_H
#define NNUE_ACCUMULATOR_H

#include "types.h"
#include "nnue/nnue_ft.h"

typedef struct
{
    Coords co;
    Piece before;
    Piece after;
} NnueFeatureChange;

// One search-owned cache per position on the active recursion path.
// Parent links and position pointers stay alive until this search node returns.
struct NnueAccumulator
{
    float values[2][NNUE_FT_HIDDEN_SIZE];
    NnueAccumulator *parent;
    const BoardState *position;
    NnueFeatureChange changes[4];
    uint8_t change_count;
    uint8_t valid;
    uint8_t refresh; // moved-king perspective(s) requiring a full reconstruction
};

// Attaches an empty cache without computing FT values. Detach with
// board_s->nnue_accumulator = NULL before the supplied cache leaves scope.
void nnue_accumulator_bind_root(BoardState *board_s, NnueAccumulator *cache);

// Copies the small board, applies the move, and records only changed features.
// No FT arithmetic is performed here. Parent and child must be distinct boards.
// The supplied cache belongs exclusively to this child until its search returns.
void nnue_prepare_child(BoardState *child, const BoardState *parent, Move move,
                        NnueAccumulator *cache);

// Recursively materializes missing perspectives and caches them at ancestors,
// so sibling searches share both ordinary updates and king refreshes.
void nnue_accumulator_ensure(const NnueFeatureTransformer *ft, BoardState *board_s);

// Compatibility API: invalidates any attached cache, like plain move_piece().
// Search paths should use nnue_prepare_child() to maintain the lazy cache chain.
BoardState *nnue_move_piece(const NnueFeatureTransformer *ft,
                          BoardState *board_s, Move move);

#endif
