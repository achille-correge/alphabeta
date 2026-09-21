#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "cnn_eval.h"
#include "types.h"


static const OrtApi *ort;

static void ort_check(OrtStatus *status)
{
    if (status) {
        fprintf(stderr, "ONNX Runtime: %s\n",
                ort->GetErrorMessage(status));
        ort->ReleaseStatus(status);
        abort();
    }
}

// Init cnn session
int cnn_init(CNN *nn, const char *model_path)
{
    OrtSessionOptions *opts = NULL;
    ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    ort_check(ort->CreateEnv(
        ORT_LOGGING_LEVEL_WARNING,
        "nn",
        &nn->env));
    ort_check(ort->CreateSessionOptions(&opts));

    /*  Pour un petit modèle séquentiel :
        commencer par 1 thread. */
    ort_check(ort->SetIntraOpNumThreads(opts, 1));
    ort_check(ort->SetSessionExecutionMode(
        opts,
        ORT_SEQUENTIAL));
    ort_check(ort->SetSessionGraphOptimizationLevel(
        opts,
        ORT_ENABLE_ALL));
    ort_check(ort->CreateSession(
        nn->env,
        model_path,
        opts,
        &nn->session));
    ort->ReleaseSessionOptions(opts);

    // Buffers CPU possédés par notre programme.
    ort_check(ort->CreateCpuMemoryInfo(
        OrtArenaAllocator,
        OrtMemTypeDefault,
        &nn->memory_info));

    /*
     * Supposons que le modèle attend :
     *
     *   [1, 18, 8, 8] float32
     *
     * Si ton ONNX attend [18,8,8], enlève simplement le 1.
     */
    const int64_t input_shape[] = {1, 18, 8, 8};

    ort_check(ort->CreateTensorWithDataAsOrtValue(
        nn->memory_info,
        nn->input,
        sizeof(nn->input),
        input_shape,
        4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &nn->input_tensor));

    /*
     * Supposons une sortie [1, 1].
     */
    const int64_t output_shape[] = {1, 1};

    ort_check(ort->CreateTensorWithDataAsOrtValue(
        nn->memory_info,
        nn->output,
        sizeof(nn->output),
        output_shape,
        2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &nn->output_tensor));

    ort_check(ort->CreateIoBinding(
        nn->session,
        &nn->binding));
    ort_check(ort->BindInput(
        nn->binding,
        "input",
        nn->input_tensor));
    ort_check(ort->BindOutput(
        nn->binding,
        "output",
        nn->output_tensor));

    return 0;
}

static inline float nn_eval(CNN *cnn)
{
    ort_check(ort->RunWithBinding(
        cnn->session,
        NULL,
        cnn->binding));

    return cnn->output[0];
}

static void set_plane(float *input, int plane)
{
    for (int i = 0; i < 64; i++)
        input[plane * 64 + i] = 1.0f;
}

void prepare_input(float input[INPUT_SIZE], BoardState *board_s)
{
    memset(input, 0, INPUT_SIZE * sizeof(*input));
    for (int i = 0; i < 8; i++)
    {
        for (int j = 0; j < 8; j++)
        {
            Piece piece = board_s->board[i][j];
            if(piece.color != EMPTY_COLOR)
                input[(6*piece.color+piece.name)*64+(7-i)*8+j] = 1.0f ;
        }
    }
    if(board_s->player == WHITE)
        set_plane(input, 12);
    if(board_s->white_kingside_castlable)
        set_plane(input, 13);
    if(board_s->white_queenside_castlable)
        set_plane(input, 14);
    if(board_s->black_kingside_castlable)
        set_plane(input, 15);
    if(board_s->black_queenside_castlable)
        set_plane(input, 16);
    if(board_s->black_pawn_passant != -1)
        input[17*64 + 8*1 + board_s->black_pawn_passant] = 1.0f ;
    if(board_s->white_pawn_passant != -1)
        input[17*64 + 8*6 + board_s->white_pawn_passant] = 1.0f ;
    
}

int cnn_eval(CNN *cnn, PositionList *board_history)
{
    // Copies the entry in ONNX's buffer
    prepare_input(cnn->input, board_history->board_s);
    return (int)(nn_eval(cnn));
}