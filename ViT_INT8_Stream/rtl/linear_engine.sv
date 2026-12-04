`include "int8_params.vh"

// Linear-layer unit: for rows r = 0 .. n_rows-1 of the input buffer and output columns
// j = col_base .. col_base + OUT_COLS - 1, computes
//     acc[r][j] = sum over d of x[r][d] * W[j][d]  +  bias[j]          (INT32)
// COLS columns per cycle, each a full IN_DIM-term dot product (dot_pipe). If COLS does not
// divide OUT_COLS, the last group of a row has fewer valid columns (out_lanes).
//
// Row r is only read once the caller has it (r < avail): the unit can start on token 0
// while the previous unit is still producing the later tokens. The input row is read
// through rd_en / rd_addr (data one cycle later on rd_data); weights and biases are in
// ROMs inside the unit. Results come out in order (row-major) on out_*; out_row_last marks
// the last column group of a row, out_last the last group of the run.
//
// ROM files (python/export_rtl_data.py), one word per line in hex:
//   W_FILE  W_DEPTH words of IN_DIM*8 bits, word j = column j, element d at bits [d*8 +: 8]
//   B_FILE  W_DEPTH words of 32 bits, bias of column j
//
// Timing: one column group per cycle, NG = ceil(OUT_COLS / COLS) groups per row, so a run
// takes n_rows * NG cycles (plus waits for input rows) and a latency of 3 + clog2(IN_DIM).
module linear_engine #(
    parameter int IN_DIM   = 64,
    parameter int COLS     = 1,
    parameter int OUT_COLS = 64,
    parameter int W_DEPTH  = 64,
    parameter     W_FILE   = "w.mem",
    parameter     B_FILE   = "b.mem"
) (
    input  logic                          clk,
    input  logic                          rst,
    input  logic                          start,
    input  logic [5:0]                    n_rows,
    input  logic [7:0]                    col_base,
    input  logic [6:0]                    avail,      // rows of the input that may be read
    output logic                          busy,
    output logic                          done,

    output logic                          rd_en,
    output logic [5:0]                    rd_addr,
    input  logic [IN_DIM*8-1:0]           rd_data,

    output logic                          out_valid,
    output logic [5:0]                    out_row,
    output logic [7:0]                    out_col,      // first column of the group
    output logic [COLS-1:0]               out_lanes,    // valid columns of the group
    output logic                          out_row_last,
    output logic                          out_last,
    output logic signed [COLS*`ACC_W-1:0] out_acc
);

    localparam int NG    = (OUT_COLS + COLS - 1) / COLS;
    localparam int GW    = (NG > 1) ? $clog2(NG) : 1;
    localparam int AW    = (W_DEPTH > 1) ? $clog2(W_DEPTH) : 1;
    localparam int WW    = IN_DIM * 8;
    localparam int BW    = COLS * `BIAS_W;
    localparam int TAG_W = 6 + 8 + 1 + 1 + COLS + BW;

    // ------------------------------------------------------------ weight and bias ROMs
    logic [WW-1:0]      wmem [0:W_DEPTH-1];
    logic [`BIAS_W-1:0] bmem [0:W_DEPTH-1];
    initial begin
        $readmemh(W_FILE, wmem);
        $readmemh(B_FILE, bmem);
    end

    // ------------------------------------------------------------ issue counters
    logic          issuing, issue;
    logic [5:0]    r, n_rows_r;
    logic [GW-1:0] g;
    logic [7:0]    col_base_r;
    logic          row_last_g, run_last;

    assign issue      = issuing && ({1'b0, r} < avail);
    assign rd_en      = issue;
    assign rd_addr    = r;
    assign row_last_g = (g == GW'(NG - 1));
    assign run_last   = row_last_g && (r == n_rows_r - 6'd1);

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
            end else if (issue) begin
                if (row_last_g) begin
                    g <= '0;
                    if (run_last)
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
    // The ROM words are registered in the same cycle as the caller's row read.
    logic            s1_valid, s1_row_last, s1_last;
    logic [5:0]      s1_row;
    logic [7:0]      s1_col;
    logic [COLS-1:0] s1_lanes;
    logic [WW-1:0]   s1_w [0:COLS-1];
    logic [BW-1:0]   s1_b;

    always_ff @(posedge clk) begin
        for (int k = 0; k < COLS; k++) begin
            int c;
            logic ok;
            c  = int'(g) * COLS + k;
            ok = (c < OUT_COLS);
            s1_w[k]                   <= wmem[ok ? AW'(int'(col_base_r) + c) : AW'(col_base_r)];
            s1_b[k*`BIAS_W +: `BIAS_W] <= bmem[ok ? AW'(int'(col_base_r) + c) : AW'(col_base_r)];
            s1_lanes[k]               <= ok;
        end
        s1_row      <= r;
        s1_col      <= col_base_r + 8'(int'(g) * COLS);
        s1_row_last <= row_last_g;
        s1_last     <= run_last;
        if (rst)
            s1_valid <= 1'b0;
        else
            s1_valid <= issue;
    end

    // ------------------------------------------------------------ stage 2: dot products
    logic                     d_valid [0:COLS-1];
    logic [TAG_W-1:0]         d_tag   [0:COLS-1];
    logic signed [`ACC_W-1:0] d_sum   [0:COLS-1];

    genvar k;
    generate
        for (k = 0; k < COLS; k++) begin : g_col
            dot_pipe #(.N(IN_DIM), .ACC_W(`ACC_W), .TAG_W(TAG_W)) u_dot (
                .clk(clk), .rst(rst),
                .in_valid(s1_valid),
                .in_tag({s1_row, s1_col, s1_row_last, s1_last, s1_lanes, s1_b}),
                .a(rd_data),
                .b(s1_w[k]),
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
        out_row      <= d_tag[0][TAG_W-1 -: 6];
        out_col      <= d_tag[0][TAG_W-7 -: 8];
        out_row_last <= d_tag[0][TAG_W-15];
        out_last     <= d_tag[0][TAG_W-16];
        out_lanes    <= d_tag[0][BW +: COLS];
        if (rst)
            out_valid <= 1'b0;
        else
            out_valid <= d_valid[0];
    end

    assign done = out_valid && out_last;

endmodule
