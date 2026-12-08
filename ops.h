/* Shared by the C graph, CPU, CUDA, HIP and Metal shaders. */
enum operation {
    BIAS,
    BIAS_SILU,
    RESIDUAL,
    SILU_GATE,
    GLU,
    DEPTH,
    SUBSAMPLE,
    TRANSPOSE,
    NORM,
    HEAD_NORM,
    ATTENTION,
    CACHE,
    WINDOW,
    ADD_SUB,
    GELU,
    GROUP_NORM,
    NUM_OPS
};
