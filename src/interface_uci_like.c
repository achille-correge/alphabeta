#include <stdio.h>
#include "alphabeta.h"
#include "types.h"
#include "chess_logic.h"
#include "debug_functions.h"
#include <string.h>
#include <time.h>
#include "transposition_tables.h"
#include "timeman.h"

void print_answer(Move best_move)
{
    if (best_move.init_co.x == -1)
    {
        printf("bestmove (none)\n");
        fflush(stdout);
    }
    else if (best_move.promotion != EMPTY_PIECE)
    {
        char promo_char = piece_type_to_char(best_move.promotion);
        if (promo_char >= 'A' && promo_char <= 'Z')
            promo_char = promo_char - 'A' + 'a'; // UCI uses lowercase
        printf("bestmove %c%c%c%c%c\n", best_move.init_co.y + 'a', best_move.init_co.x + '1', best_move.dest_co.y + 'a', best_move.dest_co.x + '1', promo_char);
        fflush(stdout);
    }
    else
    {
        printf("bestmove %c%c%c%c\n", best_move.init_co.y + 'a', best_move.init_co.x + '1', best_move.dest_co.y + 'a', best_move.dest_co.x + '1');
        fflush(stdout);
    }
}

PositionList *parse_moves(char *token, PositionList *board_history)
{
    char last_char;
    Move move;
    BoardState *new_board_s = malloc(sizeof(BoardState));
    do
    {
        *new_board_s = *board_history->board_s;
        token = strtok(NULL, " ");
        if (token == NULL)
        {
            break;
        }
        last_char = token[strlen(token) - 1];
        move.init_co.x = token[1] - '1';
        move.init_co.y = token[0] - 'a';
        move.dest_co.x = token[3] - '1';
        move.dest_co.y = token[2] - 'a';
        if (token[4] != '\0' && token[4] != '\n')
        {
            move.promotion = char_to_piece_type(token[4]);
        }
        else
        {
            move.promotion = EMPTY_PIECE;
        }
        new_board_s = move_piece(new_board_s, move);
        board_history = save_position(new_board_s, board_history);
    } while (last_char != '\n');
    free(new_board_s);
    return board_history;
}

PositionList *parse_position(char *token)
{
    PositionList *board_history = empty_list();
    BoardState *new_board_s;
    char *moves = NULL;
    token = strtok(NULL, " ");
    if (strcmp(token, "startpos") == 0 || strcmp(token, "startpos\n") == 0)
    {
        new_board_s = init_board();
    }
    else if (strcmp(token, "fen") == 0)
    {
        token = strtok(NULL, ""); // rest of the line, the FEN contains spaces so we can't strtok with " ", it would cut the fen in the middle
        moves = strstr(token, "moves");
        if (moves != NULL)
        {
            moves[-1] = '\0'; // cut the FEN before "moves"
        }
        new_board_s = FEN_to_board(token);
    }
    else
    {
        fprintf(stderr, "Error: unknown position command\n");
        exit(EXIT_FAILURE);
    }
    board_history = save_position(new_board_s, board_history);
    free(new_board_s);
    if (token[strlen(token) - 1] == '\n')
    {
        return board_history;
    }
    token = strtok(moves, " "); // moves == NULL (startpos or fen with no moves): continue on the same line
    if (strcmp(token, "moves") == 0)
    {
        board_history = parse_moves(token, board_history);
    }
    return board_history;
}

double parse_time_ms(char *token)
{
    if (token[strlen(token) - 1] == '\n')
    {
        token[strlen(token) - 1] = '\0';
    }
    if (strcmp(token, "infinite") == 0)
    {
        return -1;
    }
    return atof(token) / 1000;
}

int parse_depth(char *token)
{
    if (token[strlen(token) - 1] == '\n')
    {
        token[strlen(token) - 1] = '\0';
    }
    return atoi(token);
}

void parse_go(char *token, TranspoTable *tt, PositionList *board_history, EngineOptions *engine_options)
{
    int depth = 50;
    double wtime = 0, btime = 0;
    double winc = 0, binc = 0;
    while (token != NULL)
    {
        token = strtok(NULL, " ");
        if (token == NULL)
        {
            break;
        }
        if (strcmp(token, "depth") == 0)
        {
            token = strtok(NULL, " ");
            depth = parse_depth(token);
        }
        else if (strcmp(token, "wtime") == 0)
        {
            token = strtok(NULL, " ");
            wtime = parse_time_ms(token);
        }
        else if (strcmp(token, "btime") == 0)
        {
            token = strtok(NULL, " ");
            btime = parse_time_ms(token);
        }
        else if (strcmp(token, "winc") == 0)
        {
            token = strtok(NULL, " ");
            winc = parse_time_ms(token);
        }
        else if (strcmp(token, "binc") == 0)
        {
            token = strtok(NULL, " ");
            binc = parse_time_ms(token);
        }
        else
        {
            fprintf(stderr, "Error: unknown go command\n");
        }
    }
    double time_left = board_history->board_s->player == WHITE ? wtime : btime;
    double increment = board_history->board_s->player == WHITE ? winc : binc;
    double time = time_for_move(time_left, increment, engine_options);
    Color color = board_history->board_s->player;
    Move best_move = iterative_deepening(tt, board_history, color, depth, time);
    print_answer(best_move);
    print_board_debug(move_piece(board_history->board_s, best_move));
}

void set_hash_length(size_t mb, TranspoTable *tt, EngineOptions *engine_options)
{
    engine_options->hash_mb = mb;
    resize_tt(tt, mb*1024*1024/sizeof(TranspoTableEntry));
}

void set_threads(int threads, EngineOptions *engine_options)
{
    fprintf(stderr, "Only one thread for now");
}

void parse_setoption(char *token, TranspoTable *tt, EngineOptions *engine_options)
{
    token = strtok(NULL, " ");
    if (strcmp(token, "name") == 0)
    {
        token = strtok(NULL, " ");
        if (strcmp(token, "Hash") == 0)
        {
            token = strtok(NULL, " ");
            if (strcmp(token, "value") == 0)
            {
                token = strtok(NULL, " ");
                size_t mb = atof(token);
                set_hash_length(mb, tt, engine_options);
                return;
            }
        }
        else if (strcmp(token, "Threads") == 0)
        {
            token = strtok(NULL, " ");
            if (strcmp(token, "value") == 0)
            {
                token = strtok(NULL, " ");
                int threads = atof(token);
                set_threads(threads, engine_options);
                return;
            }
        }
        else if (strcmp(token, "Move") == 0)
        {
            token = strtok(NULL, " ");
            if (strcmp(token, "Overhead") == 0)
            {
                token = strtok(NULL, " ");
                if (strcmp(token, "value") == 0)
                {
                    token = strtok(NULL, " ");
                    engine_options->move_overhead = atof(token);
                    return;
                }
            }
        }
        else if (strcmp(token, "Clear") == 0)
        {
            token = strtok(NULL, " ");
            if (strcmp(token, "Hash\n") == 0)
            {
                clear_tt(tt);
                return;
            }
        }
    }
    fprintf(stderr, "Error: unknown command\n");
}

static const char *bench_fens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 6",
};

static double bench_wall_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Fixed-depth search over a fixed set of positions, with a fresh TT per
// position so runs are reproducible. Prints nodes and NPS on stdout.
static void run_bench(int depth)
{
    const int n = sizeof(bench_fens) / sizeof(bench_fens[0]);
    uint64_t total_nodes = 0;
    double total_search = 0, total_load = 0;
    for (int i = 0; i < n; i++)
    {
        char fen[128];
        snprintf(fen, sizeof(fen), "%s", bench_fens[i]);
        BoardState *board_s = FEN_to_board(fen);
        PositionList *board_history = save_position(board_s, empty_list());
        free(board_s);
        TranspoTable tt;
        initialize_transposition_table(&tt, 1 << 20);
        double start = bench_wall_seconds();
        Move move = iterative_deepening(&tt, board_history, board_history->board_s->player, depth, 3600);
        double elapsed = bench_wall_seconds() - start;
        SearchStats stats = iterative_deepening_last_stats();
        double search = elapsed - stats.load_seconds;
        printf("bench %d/%d: nodes %llu, search %.3f s, net load %.1f ms, move %c%c%c%c\n",
               i + 1, n, (unsigned long long)stats.nodes, search, stats.load_seconds * 1000,
               move.init_co.y + 'a', move.init_co.x + '1', move.dest_co.y + 'a', move.dest_co.x + '1');
        total_nodes += stats.nodes;
        total_search += search;
        total_load += stats.load_seconds;
        free_transposition_table(&tt);
        free_position_list(board_history);
    }
    printf("bench total: depth %d, nodes %llu, search %.3f s, nps %.0f, net load %.1f ms per search\n",
           depth, (unsigned long long)total_nodes, total_search, total_nodes / total_search,
           total_load * 1000 / n);
    fflush(stdout);
}

void answer_uci_init()
{
        printf("id name felabot 2.2.2-nnue\n");
        fflush(stdout);
        printf("id author Achille Correge\n");
        fflush(stdout);
        printf("option name Hash type spin default 384 min 1 max 65536\n"); // en Mio   // size_t entries = (size_t)mb * 1024 * 1024 / sizeof(TranspoTableEntry);
        fflush(stdout);
        printf("option name Threads type spin default 1 min 1 max 1\n");
        fflush(stdout);
        printf("option name Move Overhead type spin default 5 min 0 max 5000\n");   // en ms
        fflush(stdout);
        printf("option name Clear Hash type button\n");
        fflush(stdout);
        printf("uciok\n");
        fflush(stdout);
}

void handle_uci_command(char *command, TranspoTable *tt, PositionList *board_history, EngineOptions *engine_options)
{
    if (strlen(command) == 0)
    {
        fprintf(stderr, "Error: empty command\n");
        return;
    }
    char *token = strtok(command, " ");
    if (strcmp(token, "uci\n") == 0)
    {
        answer_uci_init();
    }
    else if (strncmp(token, "setoption", 9) == 0)
    {
        parse_setoption(token, tt, engine_options);
    }
    else if (strcmp(token, "isready\n") == 0)
    {
        printf("readyok\n");
        fflush(stdout);
    }
    else if (strncmp(token, "position", 8) == 0)
    {
        free_position_list(board_history->tail);
        if (board_history->board_s != NULL)
            free(board_history->board_s);
        PositionList *new_board_history = parse_position(token);
        *board_history = *new_board_history;
        free(new_board_history);
        print_board_debug(board_history->board_s);
    }
    else if (strncmp(token, "go", 2) == 0)
    {
        print_board_debug(board_history->board_s);
        parse_go(token, tt, board_history, engine_options);
    }
    else if (strncmp(token, "bench", 5) == 0)
    {
        token = strtok(NULL, " ");
        run_bench(token != NULL ? parse_depth(token) : 7);
    }
    else if (strcmp(token, "quit\n") == 0)
    {
        // do nothing
    }
    else if (strcmp(token, "ucinewgame\n") == 0)
    {
        // for the moment, do nothing
        // initialize_transposition_table(tt, 1 << 20);
    }
    else
    {
        fprintf(stderr, "Error: unknown command\n");
    }
}