#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>

#include "types.h"
#include "chess_logic.h"
#include "nnue/nnue_accumulator.h"
#include "eval.h"
#include "nnue/nnue_ft.h"
#include "nnue/nnue_vnni.h"
#include "alphabeta.h"
#include "bitboards_moves.h"
#include "debug_functions.h"
#include "transposition_tables.h"
#include "alphabeta_auxiliary.h"


// do an optimized version of the possible moves function using bitboards
// board_s is the current board state
// color is the color of the player to move
// return the list of possible moves

typedef struct
{
    Move move;
    int score;
} MoveScore;

// do an alpha beta search

// alpha is the best score that the maximizing player can guarantee
// beta is the best score that the minimizing player can guarantee
// return the score of the best move


static SearchStats last_search_stats;

SearchStats iterative_deepening_last_stats(void)
{
    return last_search_stats;
}

static double wall_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int hashfull(TranspoTable *tt)
{
    int used = 0;
    for (int i=0; i<1000; i++)
    {
        if (tt->entries[i].hash != 0)
        {
            used++;
        }
    }
    return used;
}

void print_uci_info(double total_time, double max_time, int depth, uint64_t nodes, Move move, MoveScore move_score, TranspoTable *tt)
{
    if (total_time<max_time)
    {
        // maybe wr should print the whole pv and not only the best next move
        // principal variation is lacking
        int time_ms = (int)lroundf(total_time * 1000.0f);
        uint64_t nps = time_ms ? (nodes*1000 / time_ms) : 0;
        printf("info depth %d score cp %d  nodes %lu nps %lu hashfull %d time %d\n",
            depth, move_score.score, nodes, nps, hashfull(tt), time_ms);
    }
}

MoveScore alphabeta(SearchContext *ctx, int alpha, int beta, int depth, PositionList *board_history, Move tested_move, Move prio_move)
{
    ctx->nodes++;
    MoveScore result;
    BoardState *board_s = board_history->board_s;
    TranspoTable * const table = ctx->table;
    const int max_depth = ctx->max_depth;
    result.move = tested_move;
    if ((threefold_hash(board_s->hash, board_history, 1) || board_s->fifty_move_rule >= 100) && depth > 0)
    {
        result.score = 0;
        return result;
    }
    if (depth >= max_depth)
    {
        // depth extension if in check (+14.0 +/- 3.4 elo)
        if (!(is_king_in_check(board_s) && depth - max_depth < 8))
        {
            // quiescence search
            result.score = quiesce(ctx, alpha, beta, depth, board_history);
            store_transposition_table_entry(table, board_s->hash, result.score, 0, empty_move(), EXACT);
            return result;
        }
    }
    MoveList move_list_val;
    MoveList *move_list = &move_list_val;
    init_possible_moves_bb(board_s, move_list);
    // Check for checks
    if (move_list->size == 0)
    {
        if (is_king_in_check(board_s))
        {
            result.score = -(MAX_SCORE - depth);
            return result;
        }
        result.score = 0;
        return result;
    }
    BoardState new_board_s_val;
    NnueAccumulator child_accumulator;
    PositionList new_board_history_val;
    BoardState *new_board_s = &new_board_s_val;
    PositionList *new_board_history = &new_board_history_val;
    new_board_history->tail = board_history;
    double time_taken;
    // Check transposition table
    int depth_to_go = max_depth - depth;
    if (depth_to_go < 0)
    {
        depth_to_go = 0;
    }
    Move tt_move = empty_move();
    int tt_depth = 0;
    if (tt_lookup(table, board_s->hash, depth_to_go, alpha, beta, &result.score, &tt_move, &tt_depth))
    {
        // Only use TT move if it's valid (to prevent hits on same hash entries with different positions)
        if (is_in_move_list(move_list, tt_move))
        {
            result.move = tt_move;
            // mate normalization
            // fprintf(stderr, "TT hit at depth %d, depth to go %d, with score %d\n", depth, depth_to_go, result.score);
            if (result.score > MAX_SCORE - 100)
            {
                result.score -= depth;
            }
            else if (result.score < -MAX_SCORE + 100)
            {
                result.score += depth;
            }
            ctx->tt_cutoffs++;
            return result;
        }
    }
    if (tt_depth > 0)
    {
        ctx->tt_hits++;
    }
    if (is_empty_move(prio_move) && tt_depth > 0)
    {
        prio_move = tt_move;
    }
    // Score moves for move ordering
    score_moves(board_s, move_list, prio_move, depth, ctx->killer_moves);
    Flag tt_flag = EXACT;
    result.score = -MAX_SCORE;
    for (int i = 0; i < move_list->size; i++)
    {
        if ((ctx->nodes << 25) == 0)
        {
            time_taken = ((double)(clock() - ctx->start_clk)) / CLOCKS_PER_SEC;
            if (time_taken > ctx->max_time)
            {
                // si on n'a pas fini d'évaluer nos coups, on prend le mieux qu'on a trouvé
                if (depth == 0)
                    {
                        fprintf(stderr, "time exceeded the limit, time taken: %f\n", time_taken);
                    }
                ctx->search_interrupted = true;
                return result;
            }
        }
        swap_best_move(move_list, i);
        Move new_move = move_list->moves[i];
        nnue_prepare_child(new_board_s, board_s, new_move, &child_accumulator);
        new_board_history->board_s = new_board_s;
        int new_score;
        MoveScore new_move_score = alphabeta(ctx, -beta, -alpha, depth + 1, new_board_history, new_move, empty_move());
        if (ctx->search_interrupted)
        {
            return result;
        }
        new_score = -new_move_score.score;
        if (new_score > result.score)
        {
            result.move = new_move;
            result.score = new_score;
        }
        if (result.score > alpha)
        {
            alpha = result.score;
        }
        if (alpha >= beta)
        {
            tt_flag = LOWERBOUND;
            insert_killer_move(ctx->killer_moves, new_move, depth);
            break;
        }
    }
    if (result.score <= alpha)      // Pour fail low, il y a sûrement eu une coupure dans les fils, donc c'est juste une upperbound
    {
        tt_flag = UPPERBOUND;
    }
    store_transposition_table_entry(table, board_s->hash, result.score, depth_to_go, result.move, tt_flag);
    return result;
}

// do an alpha beta iterative deepening search
// board_s is the current board state
// color is the color of the player to move
// max_depth is the maximum depth of the search
// return the best move found

Move iterative_deepening(TranspoTable *tt, PositionList *board_history, Color color, int max_depth, double max_time)
{
    clock_t glob_start = clock();
    Move move = empty_move();
    MoveScore new_move_score;
    clock_t start_iter, end_iter;
    double cpu_time_used;
    int score = -MAX_SCORE;
    // double nps;
    double total_nodes;
    double total_nps;
    last_search_stats = (SearchStats){0};
    double load_start = wall_seconds();
    NnueFeatureTransformer ft_val;
    NnueFeatureTransformer *ft = &ft_val;
    if (!nnue_ft_load(NNUE_FT_FILE, ft))
        abort();
    NnueHead head_val;
    NnueHead *head = &head_val;
    if (!nnue_head_load(NNUE_HEAD_FILE, head))
        abort();
    last_search_stats.load_seconds = wall_seconds() - load_start;
    // Search-local cache lifetime: bind before search, detach before returning.
    NnueAccumulator root_accumulator;
    nnue_accumulator_bind_root(board_history->board_s, &root_accumulator);
    SearchContext ctx = {
        .max_depth = 1,
        .table = tt,
        .start_clk = glob_start,
        .max_time = max_time,
        .killer_moves = { {empty_move()} },
        .ft = ft,
        .head = head
    };
    uint64_t total_total_nodes = 0;
    for (int i = 1; i <= max_depth; i++)
    {
        ctx.nodes = 0;
        ctx.quiesce_nodes = 0;
        ctx.quiesce_inodes = 0;
        ctx.tt_hits = 0;
        ctx.tt_cutoffs = 0;
        ctx.search_interrupted = false;
        ctx.max_depth = i;
        start_iter = clock();
        new_move_score = alphabeta(&ctx, -MAX_SCORE, MAX_SCORE, 0, board_history, empty_move(), move);
        end_iter = clock();
        cpu_time_used = ((double)(end_iter - start_iter)) / CLOCKS_PER_SEC;
        // nps = nodes / cpu_time_used;
        total_nodes = ctx.nodes + ctx.quiesce_nodes;
        total_total_nodes += total_nodes;
        last_search_stats.nodes += (uint64_t)ctx.nodes + (uint64_t)ctx.quiesce_nodes;
        total_nps = total_nodes / cpu_time_used;
        if (!is_empty_move(new_move_score.move))
        {
            move = new_move_score.move;
        }
        double total_time = ((double)(clock() - glob_start)) / CLOCKS_PER_SEC;
        fprintf(stderr, "depth %d: move: %c%c -> %c%c, score: %d, time taken: %f\n", i, 'a' + move.init_co.y, '1' + move.init_co.x, 'a' + move.dest_co.y, '1' + move.dest_co.x, new_move_score.score, cpu_time_used);
        // fprintf(stderr, "         nodes checked: %d, quiesce nodes: %d, quiesce inodes: %d, nps: %f, total nps: %f, tt hits: %d, tt cutoffs: %d\n", nodes, quiesce_nodes, quiesce_inodes, nps, total_nps, tt_hits, tt_cutoffs);
        fprintf(stderr, "         ab nodes: %d, quiesce nodes: %d, total nps: %f\n", ctx.nodes, ctx.quiesce_nodes, total_nps);
        // to print in the uci format
        print_uci_info(total_time, max_time, i, total_total_nodes, move, new_move_score, tt);
        if (total_time > max_time && new_move_score.score < -10000)
            fprintf(stderr, "not a single move was evaluated on last iteration (hence -mate score), taking previous score: %d as reference (move is still bestmove)\n", score);
        else
            score = new_move_score.score;
        if (abs(score) >= MAX_SCORE - 50)
        {
            fprintf(stderr, "a mate was found\n");
            break;
        }
        // if (score < -1000 && (total_time > max_time || i >= max_depth))
        // {
        //     fprintf(stderr, "surrendering\n");
        //     return empty_move();
        // }
        if (total_time > max_time)
        {
            break;
        }
    }
    board_history->board_s->nnue_accumulator = NULL;
    nnue_head_free(head);
    nnue_ft_free(ft);
    return move;
}
