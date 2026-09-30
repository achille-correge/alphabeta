#ifndef NNUE_EVAL_H
#define NNUE_EVAL_H

#include "types.h"
#include "nnue/nnue_ft.h"
#include "nnue/nnue_vnni.h"

Score nnue_eval(NnueVnniHead *head, NnueFeatureTransformer *ft, PositionList *board_history);

#endif