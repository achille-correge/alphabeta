#include "types.h"
#include "timeman.h"

float time_for_move(float time_left, float increment, EngineOptions *engine_options)
{
    float overhead = engine_options->move_overhead / 1000.0f;
    if (time_left == -1)
    {
        return 3600; // 1 hour
    }
    float time = time_left / DEFAULT_MOVES_TO_GO;
    if (increment > 0)
    {
        time += increment;
    }

    // On a un temps minimal pour trouver des coups à 1ms, si c'est plus court ff on tente
    // Si c'est plus court que l'overhead on lui laisse min_time quand même
    if (time < MIN_TIME)
        return time;
    if (time < MIN_TIME + overhead)
        return MIN_TIME;
    return time-overhead;
}
