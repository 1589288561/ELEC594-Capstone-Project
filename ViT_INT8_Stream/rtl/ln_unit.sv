`include "int8_params.vh"
`include "stream_params.vh"

// Streaming LayerNorm between two ping-pong buffers, one token at a time. Same integer
// result as the Q4.12 LayerNorm of python/vit_int8.py:
//   x    = q <<< IN_SHIFT                        (Q4.12)
//   mean = sum(x) >>> 6
//   var  = (sum((x - mean)^2) >>> 6) >>> 12     with sum((x-mean)^2) = sum(x^2) - 2*mean*sum(x) + 64*mean^2
//   std  = isqrt((var + EPS) << 12)
//   norm = ((x - mean) << 12) / std              (truncated toward zero)
//   y    = sat16(((norm * gamma) >>> 12) + beta)
//   out  = sat8(round_shift(y, OUT_SHIFT))
//
// Token t is read as soon as the producer of the input buffer has it (t < in_rows), so the
// LayerNorm follows the previous unit token by token. Each token passes two pipelines:
//   statistics  sum(q) and sum(q^2) over the 64 values (adder trees), mean, variance,
//               square root; a token can enter every cycle
//   normalize   LANES dividers, LANES elements per cycle, 64 / LANES cycles per token
// Up to FIFO_D tokens wait between the two. One image after another; the output bank is
// allocated when an image starts and the input bank is released when it is finished.
// G_FILE / B_FILE: 64 gamma / beta values (Q4.12, 16-bit hex, one per line).
module ln_unit #(
    parameter int IN_SHIFT  = `SH_LN_IN,
    parameter int OUT_SHIFT = `SH_LN_OUT,
    parameter int LANES     = `LN_LANES,
    parameter int FIFO_D    = 4,
    parameter int META_W    = 20,
    parameter     G_FILE    = "gamma.mem",
    parameter     B_FILE    = "beta.mem"
) (
    input  logic                 clk,
    input  logic                 rst,

    // input buffer (consumer port)
    input  logic                 in_valid,
    input  logic [6:0]           in_rows,
    input  logic [META_W-1:0]    in_meta,
    output logic                 rd_en,
    output logic [5:0]           rd_row,
    input  logic [`ROW_W-1:0]    rd_data,
    output logic                 in_release,

    // output buffer (producer port)
    input  logic                 out_ready,
    input  logic                 out_ptr,
    output logic                 out_alloc,
    output logic [META_W-1:0]    out_meta,
    output logic                 wr_en,
    output logic                 wr_bank,
    output logic [5:0]           wr_row,
    output logic [`D-1:0]        wr_lane,
    output logic [`ROW_W-1:0]    wr_data,
    output logic                 row_done,
    output logic                 row_done_bank
);

    `include "int8_math.vh"

    localparam int NK  = `D / LANES;                // cycles per token in the normalizer
    localparam int KW  = (NK > 1) ? $clog2(NK) : 1;
    localparam int EW  = (FIFO_D > 1) ? $clog2(FIFO_D) : 1;
    localparam int DT_W = 6 + KW + 1 + 1 + 1;        // token, chunk, sign, row last, image last

    logic signed [`LNP_W-1:0] gamma [0:`D-1];
    logic signed [`LNP_W-1:0] beta  [0:`D-1];
    initial begin
        $readmemh(G_FILE, gamma);
        $readmemh(B_FILE, beta);
    end

    // ------------------------------------------------------------ image control
    logic       run;                 // an image is being processed
    logic       ob;                  // output bank of the image
    logic [6:0] ti;                  // next token to read
    logic       img_end;             // last token written

    assign out_meta = in_meta;
    assign out_alloc = !run && in_valid && out_ready;

    // ------------------------------------------------------------ token FIFO
    logic [`ROW_W-1:0]  f_row   [0:FIFO_D-1];
    logic [5:0]         f_t     [0:FIFO_D-1];
    logic signed [31:0] f_mean  [0:FIFO_D-1];
    logic [15:0]        f_std   [0:FIFO_D-1];
    logic               f_ready [0:FIFO_D-1];   // statistics done
    logic [EW-1:0]      wp, rp;
    logic [EW:0]        f_cnt;                  // entries in use (read issued, not popped)

    logic issue, pop;
    assign issue  = run && (ti < 7'(`T)) && (ti < in_rows) && (int'(f_cnt) < FIFO_D);
    assign rd_en  = issue;
    assign rd_row = ti[5:0];

    // ------------------------------------------------------------ statistics pipeline
    logic             a_valid;
    logic [EW-1:0]    a_e;
    always_ff @(posedge clk) begin
        a_e     <= wp;
        a_valid <= rst ? 1'b0 : issue;
        if (issue)
            f_t[wp] <= ti[5:0];
        if (a_valid)
            f_row[a_e] <= rd_data;
    end

    logic                     s1_valid, s2_valid;
    logic [EW-1:0]            s1_e, s2_e;
    logic signed [`ACC_W-1:0] s1_sum, s2_sum;
    dot_pipe #(.N(`D), .ACC_W(`ACC_W), .TAG_W(EW)) u_sum (
        .clk(clk), .rst(rst), .in_valid(a_valid), .in_tag(a_e),
        .a(rd_data), .b({`D{8'd1}}),
        .out_valid(s1_valid), .out_tag(s1_e), .sum(s1_sum));
    dot_pipe #(.N(`D), .ACC_W(`ACC_W), .TAG_W(EW)) u_sumsq (
        .clk(clk), .rst(rst), .in_valid(a_valid), .in_tag(a_e),
        .a(rd_data), .b(rd_data),
        .out_valid(s2_valid), .out_tag(s2_e), .sum(s2_sum));

    logic               d_valid;
    logic [EW-1:0]      d_e;
    logic signed [63:0] d_s1, d_s2, d_mean;
    logic               q_valid;
    logic [EW-1:0]      q_e;
    logic [`ISQRT_IN-1:0] q_arg;
    always_ff @(posedge clk) begin
        // sum(x), sum(x^2), mean
        d_s1    <= 64'(s1_sum) <<< IN_SHIFT;
        d_s2    <= 64'(s2_sum) <<< (2 * IN_SHIFT);
        d_mean  <= (64'(s1_sum) <<< IN_SHIFT) >>> 6;
        d_e     <= s1_e;
        d_valid <= rst ? 1'b0 : s1_valid;
        // variance -> square-root argument; the mean goes to the FIFO entry
        begin
            logic signed [63:0] sdx2, vr;
            sdx2 = d_s2 - 2 * d_mean * d_s1 + 64 * d_mean * d_mean;
            vr   = (sdx2 >>> 6) >>> `Q412_FRAC;
            q_arg <= `ISQRT_IN'((vr + `EPS) <<< `Q412_FRAC);
        end
        q_e     <= d_e;
        q_valid <= rst ? 1'b0 : d_valid;
        if (d_valid)
            f_mean[d_e] <= d_mean[31:0];
    end

    logic                    r_valid;
    logic [EW-1:0]           r_e;
    logic [`ISQRT_IN/2-1:0]  r_root;
    isqrt_pipe #(.IN_W(`ISQRT_IN), .TAG_W(EW)) u_sqrt (
        .clk(clk), .rst(rst), .in_valid(q_valid), .in_tag(q_e), .x(q_arg),
        .out_valid(r_valid), .out_tag(r_e), .root(r_root));

    always_ff @(posedge clk)
        if (r_valid)
            f_std[r_e] <= 16'(r_root);

    // ------------------------------------------------------------ normalization
    logic          n_act;
    logic [KW-1:0] k;
    logic          n_valid;
    logic [EW-1:0] n_e;
    logic [KW-1:0] n_k;
    logic          n_rowlast, n_imglast;

    // chunk k of the FIFO head goes into the dividers
    assign pop = n_act && (k == KW'(NK - 1));

    always_ff @(posedge clk) begin
        n_e       <= rp;
        n_k       <= k;
        n_rowlast <= (k == KW'(NK - 1));
        n_imglast <= (k == KW'(NK - 1)) && (f_t[rp] == 6'(`T - 1));
        n_valid   <= rst ? 1'b0 : n_act;
    end

    logic                 dq_valid [0:LANES-1];
    logic [DT_W-1:0]      dq_tag   [0:LANES-1];
    logic [`LN_DIV_Q-1:0] dq_q     [0:LANES-1];

    genvar li;
    generate
        for (li = 0; li < LANES; li++) begin : g_lane
            logic signed [63:0]    num;
            logic                  neg;
            logic [`LN_DIV_N-1:0]  mag;
            always_comb begin
                num = (($signed(f_row[n_e][(int'(n_k)*LANES + li)*8 +: 8]) <<< IN_SHIFT) - f_mean[n_e]) <<< `Q412_FRAC;
                neg = num[63];
                mag = `LN_DIV_N'(neg ? -num : num);
            end
            div_pipe #(.N_W(`LN_DIV_N), .D_W(`LN_DIV_D), .Q_W(`LN_DIV_Q), .TAG_W(DT_W)) u_div (
                .clk(clk), .rst(rst),
                .in_valid(n_valid), .in_tag({f_t[n_e], n_k, neg, n_rowlast, n_imglast}),
                .num(mag), .den(f_std[n_e]),
                .out_valid(dq_valid[li]), .out_tag(dq_tag[li]), .q(dq_q[li]));
        end
    endgenerate

    logic [5:0]    o_t;
    logic [KW-1:0] o_k;
    assign o_t = dq_tag[0][DT_W-1 -: 6];
    assign o_k = dq_tag[0][DT_W-7 -: KW];

    always_ff @(posedge clk) begin
        wr_row  <= o_t;
        wr_bank <= ob;
        wr_lane <= '0;
        wr_data <= '0;
        for (int i = 0; i < LANES; i++) begin
            logic signed [63:0] norm, y;
            int e;
            e    = int'(o_k) * LANES + i;
            norm = dq_tag[i][2] ? -$signed({1'b0, dq_q[i]}) : $signed({1'b0, dq_q[i]});
            y    = sat16(((norm * gamma[e]) >>> `Q412_FRAC) + beta[e]);
            wr_lane[e]        <= 1'b1;
            wr_data[e*8 +: 8] <= sat8(round_shift(y, OUT_SHIFT));
        end
        row_done_bank <= ob;
        if (rst) begin
            wr_en    <= 1'b0;
            row_done <= 1'b0;
            img_end  <= 1'b0;
        end else begin
            wr_en    <= dq_valid[0];
            row_done <= dq_valid[0] && dq_tag[0][1];
            img_end  <= dq_valid[0] && dq_tag[0][0];
        end
    end

    // ------------------------------------------------------------ control and FIFO pointers
    assign in_release = img_end;

    always_ff @(posedge clk) begin
        if (rst) begin
            run   <= 1'b0;
            ti    <= '0;
            wp    <= '0;
            rp    <= '0;
            f_cnt <= '0;
            n_act <= 1'b0;
            k     <= '0;
            for (int e = 0; e < FIFO_D; e++)
                f_ready[e] <= 1'b0;
        end else begin
            if (out_alloc) begin
                run <= 1'b1;
                ob  <= out_ptr;
                ti  <= '0;
            end else if (img_end) begin
                run <= 1'b0;
            end
            if (issue) begin
                ti <= ti + 7'd1;
                wp <= (wp == EW'(FIFO_D - 1)) ? '0 : wp + EW'(1);
            end
            f_cnt <= f_cnt + (issue ? 1 : 0) - (pop ? 1 : 0);
            if (r_valid)
                f_ready[r_e] <= 1'b1;
            // normalizer: start on a head entry with its statistics, LANES elements per cycle
            if (!n_act) begin
                if (f_ready[rp]) begin
                    n_act <= 1'b1;
                    k     <= '0;
                end
            end else if (k == KW'(NK - 1)) begin
                f_ready[rp] <= 1'b0;
                rp    <= (rp == EW'(FIFO_D - 1)) ? '0 : rp + EW'(1);
                n_act <= 1'b0;
            end else begin
                k <= k + KW'(1);
            end
        end
    end

endmodule
