#ifndef TIMEMAN_H
#define TIMEMAN_H

#include "types.h"

float time_for_move(float time_left, float increment, EngineOptions *engine_options);

// les constantes sont en s
static const float MIN_TIME = 0.002;
static const int DEFAULT_MOVES_TO_GO = 40;

#endif
