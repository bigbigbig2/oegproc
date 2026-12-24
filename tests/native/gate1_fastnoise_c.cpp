#define FNL_IMPL
#include "FastNoiseLite_c.h"

extern "C" float gate1_fastnoise_c_sample(
    int mode,
    int seed,
    float frequency,
    float x,
    float y
) {
    fnl_state state = fnlCreateState();
    state.seed = seed;
    state.frequency = frequency;
    state.noise_type = mode == 2 ? FNL_NOISE_VALUE :
                       mode == 0 ? FNL_NOISE_OPENSIMPLEX2S : FNL_NOISE_CELLULAR;
    state.fractal_type = FNL_FRACTAL_NONE;
    state.cellular_distance_func = FNL_CELLULAR_DISTANCE_EUCLIDEANSQ;
    state.cellular_return_type = FNL_CELLULAR_RETURN_TYPE_DISTANCE;
    return fnlGetNoise2D(&state, x, y);
}
