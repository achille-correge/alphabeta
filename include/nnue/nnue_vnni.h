#ifndef NNUE_VNNI_H
#define NNUE_VNNI_H

#include <stdint.h>

/* Version 2: uint16 activations, int16 weights, int64 corrected biases.
 * The historical API names are retained for existing callers. */
#define NNUE_VNNI_MAX_LAYERS 3

typedef struct {
    uint32_t in_dim, out_dim, out_padded, flags;
    float input_scale, weight_scale, pre_scale, next_scale;
    float acc_to_pre, pre_to_next;
    uint16_t input_zp;
    int16_t weight_zp;
    uint16_t pre_zp, next_zp;
    int64_t *bias;
    int16_t *weights;
} NnueVnniLayer;

typedef struct {
    uint32_t num_layers;
    NnueVnniLayer layers[NNUE_VNNI_MAX_LAYERS];
} NnueVnniHead;

int nnue_vnni_load(const char *filename, NnueVnniHead *head);
void nnue_vnni_free(NnueVnniHead *head);
// acc_stm: side to move's accumulator, acc_nstm: opponent's. Score is from the side to move's view.
float nnue_vnni_eval(const NnueVnniHead *head, const float acc_stm[256], const float acc_nstm[256]);

#endif