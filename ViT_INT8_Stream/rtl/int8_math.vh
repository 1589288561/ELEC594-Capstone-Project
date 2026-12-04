// Arithmetic helpers (included inside a module). The integer expressions are the same as
// round_shift() and sat() in python/vit_int8.py.

// Right shift by s with round half up: (x + 2^(s-1)) >>> s. A shift of 0 returns x.
function automatic logic signed [63:0] round_shift(input logic signed [63:0] x, input integer s);
    if (s > 0)
        round_shift = (x + (64'sd1 <<< (s - 1))) >>> s;
    else
        round_shift = x;
endfunction

function automatic logic signed [7:0] sat8(input logic signed [63:0] x);
    if (x > 64'sd127)
        sat8 = 8'sd127;
    else if (x < -64'sd128)
        sat8 = -8'sd128;
    else
        sat8 = x[7:0];
endfunction

function automatic logic signed [15:0] sat16(input logic signed [63:0] x);
    if (x > 64'sd32767)
        sat16 = 16'sd32767;
    else if (x < -64'sd32768)
        sat16 = -16'sd32768;
    else
        sat16 = x[15:0];
endfunction

function automatic logic signed [31:0] sat32(input logic signed [63:0] x);
    if (x > 64'sd2147483647)
        sat32 = 32'sh7fffffff;
    else if (x < -64'sd2147483648)
        sat32 = 32'sh80000000;
    else
        sat32 = x[31:0];
endfunction
