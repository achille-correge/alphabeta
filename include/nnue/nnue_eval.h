#ifndef NNUE_EVAL_H
#define NNUE_EVAL_H

#include "types.h"
#include "nnue/nnue_ft.h"
#include "nnue/nnue_head_f32.h"
#include "nnue/nnue_vnni.h"

// Directory holding the network files; override with -DNNUE_DIR='"/some/dir/"'.
#ifndef NNUE_DIR
#define NNUE_DIR "/usr/local/share/felabot/"
#endif

#define NNUE_FT_FILE NNUE_DIR "ft_acc_HKP_256_3232_v5.bin"

// Head selection: FP32 by default, the int16 head with -DNNUE_INT16_HEAD.
#ifdef NNUE_INT16_HEAD
typedef NnueVnniHead NnueHead;
#define NNUE_HEAD_FILE NNUE_DIR "head_vnni_nnue_HKP_256_3232_v5_int16.bin"
#define nnue_head_load nnue_vnni_load
#define nnue_head_free nnue_vnni_free
#define nnue_head_eval nnue_vnni_eval
#else
typedef NnueHeadF32 NnueHead;
#define NNUE_HEAD_FILE NNUE_DIR "head_f32_HKP_256_3232_v5.bin"
#define nnue_head_load nnue_head_f32_load
#define nnue_head_free nnue_head_f32_free
#define nnue_head_eval nnue_head_f32_eval
#endif

Score nnue_eval(NnueHead *head, NnueFeatureTransformer *ft, PositionList *board_history);

#endif
