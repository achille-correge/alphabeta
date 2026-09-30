#include <stddef.h>
#include <stdio.h>

#include "types.h"
#include "nnue/nnue_eval.h"
#include "nnue/nnue_ft.h"
#include "nnue/nnue_vnni.h"

#include "chess_logic.h"

void write_features(uint32_t features_w[32], uint32_t features_b[32], BoardState *board_s)
{
    int k=0;
    int wking_loc = (__builtin_ctzll(board_s->all_pieces_bb[0][KING]) ^ 56 )+1; //flipped
    int bking_loc = __builtin_ctzll(board_s->all_pieces_bb[1][KING]) +1;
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

Score nnue_eval(NnueVnniHead *head, NnueFeatureTransformer *ft, PositionList *board_history)
{
    uint32_t features_w[32] = {[0 ... 31] = 40960};
    uint32_t features_b[32] = {[0 ... 31] = 40960};
    write_features(features_w, features_b, board_history->board_s);
    // printf("[[");
    // for(int i=0; i<32; i++)
    // {
    //     printf("%d ", features_w[i]);
    // }
    // printf("]\n");
    // printf("[");
    // for(int i=0; i<32; i++)
    // {
    //     printf("%d ", features_b[i]);
    // }
    // printf("]]\n\n");
    _Alignas(32) float acc_w[256];
    _Alignas(32) float acc_b[256];
    
    // printf("[");
    // for(int i=0; i<256; i++)
    // {
    //     printf("%f", acc_w[i]);
    //     printf("%f", acc_b[i]);
    // }
    // printf("]\n");
    nnue_ft_compute_accumulator(
        ft,
        features_w,
        sizeof(features_w)
            / sizeof(features_w[0]),
        acc_w
    );
    nnue_ft_compute_accumulator(
        ft,
        features_b,
        sizeof(features_b)
            / sizeof(features_b[0]),
        acc_b
    );
    int score = (int)nnue_vnni_eval( head, acc_w, acc_b );
    // printf("%d", score);
    return score;

}