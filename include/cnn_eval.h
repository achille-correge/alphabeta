#ifndef CNN_EVAL_H
#define CNN_EVAL_H

#include <onnxruntime_c_api.h>
#include <stdlib.h>
#include "types.h"

#define INPUT_SIZE (18 * 8 * 8)

typedef struct {
    OrtEnv *env;
    OrtSession *session;

    OrtMemoryInfo *memory_info;

    OrtValue *input_tensor;
    OrtValue *output_tensor;

    OrtIoBinding *binding;

    float input[INPUT_SIZE];
    float output[1];
} CNN;

int cnn_init(CNN *cnn, const char *model_path);
int cnn_eval(CNN *cnn, PositionList *board_history);
#endif