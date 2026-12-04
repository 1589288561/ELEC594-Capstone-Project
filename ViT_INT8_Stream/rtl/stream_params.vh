`ifndef VIT_STREAM_PARAMS_VH
`define VIT_STREAM_PARAMS_VH

// Fixed parameters of the streaming units. The parallelism of the matrix units (columns or
// keys per cycle, per block) is in alloc_params.vh, written by python/alloc_search.py.
`define LN_LANES    8    // LayerNorm: elements normalized per cycle (dividers); divides D

// Dividers and square root (exact integer results, one result bit per pipeline stage).
`define LN_DIV_N    29   // |(x - mean) << 12| < 2^29
`define LN_DIV_D    16   // std < 2^16
`define LN_DIV_Q    23   // |norm| < 2^23
`define SM_DIV_N    16   // (e << 7) + sum / 2 < 2^16
`define SM_DIV_D    14   // row sum < 2^14
`define SM_DIV_Q    8    // probability before saturation < 2^8
`define ISQRT_IN    32   // (var + EPS) << 12 < 2^32

`endif
