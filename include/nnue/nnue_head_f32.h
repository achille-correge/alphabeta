#ifndef NNUE_HEAD_F32_H
#define NNUE_HEAD_F32_H

#include <stdint.h>

/* FP32 head 512 -> 32 -> 32 -> 1 (ReLU between layers), file NNUEHF01
 * written by export_head_fp32() in nn/nnue_src/nnue.py.
 * Weights are stored transposed, [in][out], so one input adds one row. */
#define NNUE_HEAD_F32_IN 512
#define NNUE_HEAD_F32_H1 32
#define NNUE_HEAD_F32_H2 32

typedef struct {
    float *w1; // [512][32]
    float *b1; // [32]
    float *w2; // [32][32]
    float *b2; // [32]
    float *w3; // [32]
    float b3;
    void *storage; // single 64-byte aligned block holding every array above
} NnueHeadF32;

int nnue_head_f32_load(const char *filename, NnueHeadF32 *head);
void nnue_head_f32_free(NnueHeadF32 *head);
// acc_stm: side to move's accumulator, acc_nstm: opponent's. Score is from the side to move's view.
float nnue_head_f32_eval(const NnueHeadF32 *head, const float acc_stm[256], const float acc_nstm[256]);

#endif
