/* Reference for test_distill.py. Links to the same portable SIMD implementation
 * as the plugin, without using Python to reproduce its private state layout. */
#include "nam_a2lite.h"
#include "nam_a2full.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#define RENDER(size, api, nweights)                                                      \
    EXPORT int run_##size(const float* weights, const float* input, float* output,         \
                          int samples, int warm)                                         \
    {                                                                                    \
        api##_weights_t capture;                                                         \
        api##_state_t state;                                                             \
        api##_t model;                                                                   \
        if (api##_load_weights(&capture, weights, nweights))                             \
            return -1;                                                                   \
        api##_init(&model, &capture, &state);                                            \
        if (warm)                                                                        \
            api##_prewarm(&model);                                                       \
        while (samples > 0) {                                                            \
            const int n = samples < 64 ? samples : 64;                                   \
            api##_process(&model, &input, &output, n);                                   \
            input += n;                                                                  \
            output += n;                                                                 \
            samples -= n;                                                                \
        }                                                                                \
        return 0;                                                                        \
    }
RENDER(lite, nam_a2lite, 1871)
RENDER(full, nam_a2full, 12146)
