`ifndef VIT_STREAM_PARAMS_VH
`define VIT_STREAM_PARAMS_VH

// Parallelism of the compute units (how much work each unit does per clock cycle).
// Every unit takes one token row (or one query row) at a time and computes a few output
// columns of it per cycle; each column is a full dot product computed by a pipelined
// multiplier array with an adder tree.
//
//   unit             per cycle                                  multipliers
//   Q / K / V        1 column of each of Wq, Wk, Wv (64 terms)   3 x 64 = 192
//   score Q.K^T      5 keys (16 terms each)                      5 x 16 =  80
//   P.V              1 column of V (50 terms)                    1 x 50 =  50
//   FC1              2 columns (64 terms each)                   2 x 64 = 128
//   FC2              1 column (128 terms)                        1 x 128 = 128
//   LayerNorm        8 elements (squares, gamma scaling)         8 + 8  =  16
//   softmax          5 elements of a row (exp table, divider)    5 dividers
//   patch embedding  1 column (16 pixels)                        16
//   classifier       1 column (64 terms)                         64
`define FC1_COLS    2    // FC1 output columns per cycle
`define SCORE_KEYS  5    // keys per cycle in Q.K^T, also the softmax lanes; divides T
`define LN_LANES    8    // LayerNorm elements per cycle; divides D

// Dividers and square root (exact integer results, one result bit per pipeline stage).
`define LN_DIV_N    29   // |(x - mean) << 12| < 2^29
`define LN_DIV_D    16   // std < 2^16
`define LN_DIV_Q    23   // |norm| < 2^23
`define SM_DIV_N    16   // (e << 7) + sum / 2 < 2^16
`define SM_DIV_D    14   // row sum < 2^14
`define SM_DIV_Q    8    // probability before saturation < 2^8
`define ISQRT_IN    32   // (var + EPS) << 12 < 2^32

`endif
