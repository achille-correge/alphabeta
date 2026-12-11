#ifndef NNUE_VNNI_H
#define NNUE_VNNI_H

#include <stdint.h>


#define NNUE_VNNI_MAX_LAYERS 3
#define NNUE_VNNI_FLAG_RELU  1


typedef struct {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t out_padded;
    uint32_t flags;

    float input_scale;
    float weight_scale;
    float pre_scale;
    float next_scale;

    float acc_to_pre;
    float pre_to_next;

    uint8_t input_zp;
    int8_t  weight_zp;
    uint8_t pre_zp;
    uint8_t next_zp;

    int32_t *bias;
    int8_t  *weights;

} NnueVnniLayer;


typedef struct {
    uint32_t num_layers;

    NnueVnniLayer layers[
        NNUE_VNNI_MAX_LAYERS
    ];

} NnueVnniHead;


int nnue_vnni_load(
    const char *filename,
    NnueVnniHead *head
);

void nnue_vnni_free(
    NnueVnniHead *head
);

float nnue_vnni_eval(
    const NnueVnniHead *head,
    const float acc_w[256],
    const float acc_b[256]
);


#endif