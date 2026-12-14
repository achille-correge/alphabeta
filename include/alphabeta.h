#ifndef ALPHABETA_H
#define ALPHABETA_H

#include "chess_logic.h"
#include "types.h"
#include "eval.h"
#include "nnue/nnue_ft.h"
#include "nnue/nnue_eval.h"

typedef struct {
    int max_depth;
    TranspoTable *table;
    clock_t start_clk;
    double max_time;
    int nodes;
    int tt_hits;
    int tt_cutoffs;
    int quiesce_nodes;
    int quiesce_inodes;
    bool search_interrupted;
    Move killer_moves[2][MAX_SEARCH_PLY];
    NnueFeatureTransformer *ft;
    NnueHead *head;
} SearchContext;

typedef struct {
    uint64_t nodes;      // alpha-beta + quiescence nodes, summed over all iterations
    double load_seconds; // wall time spent loading the NNUE files
} SearchStats;

// Statistics of the most recent iterative_deepening() call.
SearchStats iterative_deepening_last_stats(void);

Move iterative_deepening(TranspoTable *tt, PositionList *board_history, Color color, int max_depth, double max_time);

#endif