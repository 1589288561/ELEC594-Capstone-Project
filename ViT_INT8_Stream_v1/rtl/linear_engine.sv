`include "int8_params.vh"

// Linear-layer unit: for rows r = 0 .. n_rows-1 of the input buffer and output columns
// j = col_base .. col_base + OUT_COLS - 1, computes
//     acc[r][j] = sum over d of x[r][d] * W[j][d]  +  bias[j]          (INT32)
// COLS columns per cycle, each a full IN_DIM-term dot product (dot_pipe). The input row
// is read from the caller's buffer through rd_en / rd_addr (data one cycle later on
// rd_data); the weights and biases are in ROMs inside the unit. Results come out in order
// (row-major, COLS columns at a time) on out_*; the caller requantizes and stores them.
//
// ROM files (python/export_rtl_data.py), one word per line in hex:
//   W_FILE  W_DEPTH words of COLS*IN_DIM*8 bits; word i holds columns i*COLS .. i*COLS+COLS-1,
//           column k at bits [k*IN_DIM*8 +: IN_DIM*8], element d of a column at [d*8 +: 8]
//   B_FILE  W_DEPTH words of COLS*32 bits, bias of column k at bits [k*32 +: 32]
//
// Timing: one column group per cycle, NG = OUT_COLS / COLS groups per row, so a run takes
// n_rows * NG cycles plus a latency of LAT = 3 + clog2(IN_DIM) cycles.
module linear_engine #(
    parameter int IN_DIM   = 64,
    parameter int COLS     = 1,
    parameter int OUT_COLS = 64,
    parameter int W_DEPTH  = 64,
    parameter     W_FILE   = "w.mem",
    parameter     B_FILE   = "b.mem"
) (
    input  logic                         clk,
    input  logic                         rst,
    input  logic                         start,
    input  logic [5:0]                   n_rows,
    input  logic [7:0]                   col_base,
    output logic                         busy,
    output logic                         done,

    output logic                         rd_en,
    output logic [5:0]                   rd_addr,
    input  logic [IN_DIM*8-1:0]          rd_data,

    output logic                         out_valid,
    output logic [5:0]                   out_row,
    output logic [7:0]                   out_col,
    output logic                         out_last,
    output logic signed [COLS*`ACC_W-1:0] out_acc
);

    localparam int NG    = OUT_COLS / COLS;
    localparam int GW    = (NG > 1) ? $clog2(NG) : 1;
    localparam int AW    = (W_DEPTH > 1) ? $clog2(W_DEPTH) : 1;
    localparam int WW    = COLS * IN_DIM * 8;
    localparam int BW    = COLS * `BIAS_W;
    localparam int TAG_W = 6 + 8 + 1 + BW;

    // ------------------------------------------------------------ weight and bias ROMs
    logic [WW-1:0] wmem [0:W_DEPTH-1];
    logic [BW-1:0] bmem [0:W_DEPTH-1];
    initial begin
        $readmemh(W_FILE, wmem);
        $readmemh(B_FILE, bmem);
    end

    // ------------------------------------------------------------ issue counters
    logic          issuing;
    logic [5:0]    r, n_rows_r;
    logic [GW-1:0] g;
    logic [7:0]    col_base_r;
    logic [AW-1:0] waddr;

    assign waddr   = AW'(col_base_r / COLS) + AW'(g);
    assign rd_en   = issuing;
    assign rd_addr = r;

    always_ff @(posedge clk) begin
        if (rst) begin
            issuing <= 1'b0;
            busy    <= 1'b0;
        end else begin
            if (start) begin
                issuing    <= 1'b1;
                busy       <= 1'b1;
                r          <= '0;
                g          <= '0;
                n_rows_r   <= n_rows;
                col_base_r <= col_base;
            end else if (issuing) begin
                if (g == GW'(NG - 1)) begin
                    g <= '0;
                    if (r == n_rows_r - 6'd1)
                        issuing <= 1'b0;
                    else
                        r <= r + 6'd1;
                end else begin
                    g <= g + GW'(1);
                end
            end
            if (out_valid && out_last)
                busy <= 1'b0;
        end
    end

    // ------------------------------------------------------------ stage 1: ROM read
    // The ROM words are registered in the same cycle as the caller's row read, so both
    // arrive together.
    logic          s1_valid, s1_last;
    logic [5:0]    s1_row;
    logic [7:0]    s1_col;
    logic [WW-1:0] s1_w;
    logic [BW-1:0] s1_b;

    always_ff @(posedge clk) begin
        s1_w   <= wmem[waddr];
        s1_b   <= bmem[waddr];
        s1_row <= r;
        s1_col <= col_base_r + 8'(g * COLS);
        s1_last <= (r == n_rows_r - 6'd1) && (g == GW'(NG - 1));
        if (rst)
            s1_valid <= 1'b0;
        else
            s1_valid <= issuing;
    end

    // ------------------------------------------------------------ stage 2: dot products
    logic                    d_valid [0:COLS-1];
    logic [TAG_W-1:0]        d_tag   [0:COLS-1];
    logic signed [`ACC_W-1:0] d_sum  [0:COLS-1];

    genvar k;
    generate
        for (k = 0; k < COLS; k++) begin : g_col
            dot_pipe #(.N(IN_DIM), .ACC_W(`ACC_W), .TAG_W(TAG_W)) u_dot (
                .clk(clk), .rst(rst),
                .in_valid(s1_valid),
                .in_tag({s1_row, s1_col, s1_last, s1_b}),
                .a(rd_data),
                .b(s1_w[k*IN_DIM*8 +: IN_DIM*8]),
                .out_valid(d_valid[k]),
                .out_tag(d_tag[k]),
                .sum(d_sum[k])
            );
        end
    endgenerate

    // ------------------------------------------------------------ stage 3: add the bias
    always_ff @(posedge clk) begin
        for (int c = 0; c < COLS; c++)
            out_acc[c*`ACC_W +: `ACC_W] <= d_sum[c] + $signed(d_tag[0][c*`BIAS_W +: `BIAS_W]);
        out_row  <= d_tag[0][TAG_W-1 -: 6];
        out_col  <= d_tag[0][TAG_W-7 -: 8];
        out_last <= d_tag[0][BW];
        if (rst)
            out_valid <= 1'b0;
        else
            out_valid <= d_valid[0];
    end

    assign done = out_valid && out_last;

endmodule
