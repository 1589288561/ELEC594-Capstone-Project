`include "int8_params.vh"
`include "stream_params.vh"

// LayerNorm unit: normalizes tokens t = 0 .. n_tok-1 of the input buffer (64 INT8 values
// each) and writes them to the output buffer. Same integer result as the Q4.12 LayerNorm of
// python/vit_int8.py:
//   x    = q <<< IN_SHIFT                        (Q4.12)
//   mean = sum(x) >>> 6
//   var  = (sum((x - mean)^2) >>> 6) >>> 12
//   std  = isqrt((var + EPS) << 12)
//   norm = ((x - mean) << 12) / std              (truncated toward zero)
//   y    = sat16(((norm * gamma) >>> 12) + beta)
//   out  = sat8(round_shift(y, OUT_SHIFT))
// Two passes over the tokens, LANES elements per cycle:
//   pass 1  sums of q and q^2 per token; sum((x - mean)^2) = sum(x^2) - 2*mean*sum(x) + 64*mean^2
//           (exact in integers); mean and std are kept per token
//   pass 2  normalization with LANES pipelined dividers, results written LANES at a time
// Each pass takes n_tok * 64 / LANES cycles plus its pipeline latency.
// G_FILE / B_FILE: 64 gamma / beta values (Q4.12, 16-bit hex, one per line).
module ln_engine #(
    parameter int IN_SHIFT  = `SH_LN_IN,
    parameter int OUT_SHIFT = `SH_LN_OUT,
    parameter int LANES     = `LN_LANES,
    parameter     G_FILE    = "gamma.mem",
    parameter     B_FILE    = "beta.mem"
) (
    input  logic                 clk,
    input  logic                 rst,
    input  logic                 start,
    input  logic [5:0]           n_tok,
    output logic                 busy,
    output logic                 done,

    output logic                 rd_en,
    output logic [5:0]           rd_addr,
    input  logic [`ROW_W-1:0]    rd_data,

    output logic                 wr_en,
    output logic [5:0]           wr_addr,
    output logic [`D-1:0]        wr_lane,
    output logic [`ROW_W-1:0]    wr_data
);

    `include "int8_math.vh"

    localparam int NK = `D / LANES;               // cycles per token in each pass
    localparam int KW = (NK > 1) ? $clog2(NK) : 1;
    localparam int DIV_TAG_W = 6 + KW + 1 + 1;    // token, chunk, sign, last

    // ------------------------------------------------------------ parameters and state
    logic signed [`LNP_W-1:0] gamma [0:`D-1];
    logic signed [`LNP_W-1:0] beta  [0:`D-1];
    initial begin
        $readmemh(G_FILE, gamma);
        $readmemh(B_FILE, beta);
    end

    logic signed [31:0] mean_mem [0:`T-1];        // mean of x per token (Q4.12)
    logic        [15:0] std_mem  [0:`T-1];        // std per token (Q4.12)

    typedef enum logic [2:0] {L_IDLE, L_P1, L_P1_WAIT, L_P2, L_P2_WAIT} lstate_t;
    lstate_t st;

    logic [5:0]    t, n_tok_r;
    logic [KW-1:0] k;
    logic          issuing;
    logic          last_issue;
    logic          p1_end, p2_end;               // last result of the pass written

    assign issuing    = (st == L_P1) || (st == L_P2);
    assign last_issue = (t == n_tok_r - 6'd1) && (k == KW'(NK - 1));
    assign rd_en      = issuing;
    assign rd_addr    = t;
    assign busy       = (st != L_IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            st   <= L_IDLE;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
                L_IDLE: if (start) begin
                    st      <= L_P1;
                    t       <= '0;
                    k       <= '0;
                    n_tok_r <= n_tok;
                end
                L_P1, L_P2: begin
                    if (last_issue) begin
                        st <= (st == L_P1) ? L_P1_WAIT : L_P2_WAIT;
                    end
                    if (k == KW'(NK - 1)) begin
                        k <= '0;
                        t <= last_issue ? 6'd0 : t + 6'd1;
                    end else begin
                        k <= k + KW'(1);
                    end
                end
                L_P1_WAIT: if (p1_end) st <= L_P2;
                L_P2_WAIT: if (p2_end) begin
                    st   <= L_IDLE;
                    done <= 1'b1;
                end
                default: st <= L_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ pass 1: statistics
    // a: the row arrives; lane sums of q and q^2 are registered.
    logic          a1_valid, a1_last;
    logic [5:0]    a1_t;
    logic [KW-1:0] a1_k;
    logic signed [31:0] b1_s, b1_s2;
    logic          b1_valid, b1_last, b1_klast;
    logic [5:0]    b1_t;
    logic signed [31:0] acc_s, acc_s2;
    logic          c1_valid, c1_last;
    logic [5:0]    c1_t;
    logic signed [31:0] c1_sq, c1_sq2;
    logic          d1_valid, d1_last;
    logic [5:0]    d1_t;
    logic signed [63:0] d1_s1, d1_s2, d1_mean;
    logic          sq_valid, sq_last;
    logic [5:0]    sq_t;
    logic [`ISQRT_IN-1:0] sq_arg;
    logic          r1_valid;
    logic [6:0]    r1_tag;
    logic [`ISQRT_IN/2-1:0] r1_root;

    always_ff @(posedge clk) begin
        // a: tags of the row being read
        a1_t    <= t;
        a1_k    <= k;
        a1_last <= last_issue;
        // b: lane sums
        begin
            logic signed [31:0] s, s2;
            s  = '0;
            s2 = '0;
            for (int i = 0; i < LANES; i++) begin
                logic signed [7:0] q;
                q  = $signed(rd_data[(int'(a1_k)*LANES + i)*8 +: 8]);
                s  = s + q;
                s2 = s2 + q * q;
            end
            b1_s  <= s;
            b1_s2 <= s2;
        end
        b1_t     <= a1_t;
        b1_klast <= (a1_k == KW'(NK - 1));
        b1_last  <= a1_last;
        // c: token sums
        if (b1_valid) begin
            if (b1_klast) begin
                acc_s  <= '0;
                acc_s2 <= '0;
            end else begin
                acc_s  <= acc_s + b1_s;
                acc_s2 <= acc_s2 + b1_s2;
            end
        end
        c1_sq   <= acc_s + b1_s;
        c1_sq2  <= acc_s2 + b1_s2;
        c1_t    <= b1_t;
        c1_last <= b1_last;
        // d: sum(x), sum(x^2) and mean
        d1_s1   <= 64'(c1_sq) <<< IN_SHIFT;
        d1_s2   <= 64'(c1_sq2) <<< (2 * IN_SHIFT);
        d1_mean <= (64'(c1_sq) <<< IN_SHIFT) >>> 6;
        d1_t    <= c1_t;
        d1_last <= c1_last;
        // e: variance -> square-root argument; the mean is stored
        begin
            logic signed [63:0] sdx2, vr;
            sdx2 = d1_s2 - 2 * d1_mean * d1_s1 + 64 * d1_mean * d1_mean;
            vr   = (sdx2 >>> 6) >>> `Q412_FRAC;
            sq_arg <= `ISQRT_IN'((vr + `EPS) <<< `Q412_FRAC);
        end
        sq_t    <= d1_t;
        sq_last <= d1_last;
        if (d1_valid)
            mean_mem[d1_t] <= d1_mean[31:0];
        // f: std from the square root
        if (r1_valid)
            std_mem[r1_tag[6:1]] <= 16'(r1_root);

        if (rst) begin
            a1_valid <= 1'b0;
            b1_valid <= 1'b0;
            c1_valid <= 1'b0;
            d1_valid <= 1'b0;
            sq_valid <= 1'b0;
            acc_s    <= '0;
            acc_s2   <= '0;
        end else begin
            a1_valid <= (st == L_P1);
            b1_valid <= a1_valid;
            c1_valid <= b1_valid && b1_klast;
            d1_valid <= c1_valid;
            sq_valid <= d1_valid;
        end
    end

    isqrt_pipe #(.IN_W(`ISQRT_IN), .TAG_W(7)) u_sqrt (
        .clk(clk), .rst(rst),
        .in_valid(sq_valid), .in_tag({sq_t, sq_last}), .x(sq_arg),
        .out_valid(r1_valid), .out_tag(r1_tag), .root(r1_root)
    );

    assign p1_end = r1_valid && r1_tag[0];

    // ------------------------------------------------------------ pass 2: normalization
    logic          a2_valid, a2_last;
    logic [5:0]    a2_t;
    logic [KW-1:0] a2_k;

    always_ff @(posedge clk) begin
        a2_t    <= t;
        a2_k    <= k;
        a2_last <= last_issue;
        if (rst)
            a2_valid <= 1'b0;
        else
            a2_valid <= (st == L_P2);
    end

    logic                       dq_valid [0:LANES-1];
    logic [DIV_TAG_W-1:0]       dq_tag   [0:LANES-1];
    logic [`LN_DIV_Q-1:0]       dq_q     [0:LANES-1];

    genvar li;
    generate
        for (li = 0; li < LANES; li++) begin : g_lane
            logic signed [63:0] num;
            logic               neg;
            logic [`LN_DIV_N-1:0] mag;
            always_comb begin
                num = (($signed(rd_data[(int'(a2_k)*LANES + li)*8 +: 8]) <<< IN_SHIFT) - mean_mem[a2_t]) <<< `Q412_FRAC;
                neg = num[63];
                mag = `LN_DIV_N'(neg ? -num : num);
            end
            div_pipe #(.N_W(`LN_DIV_N), .D_W(`LN_DIV_D), .Q_W(`LN_DIV_Q), .TAG_W(DIV_TAG_W)) u_div (
                .clk(clk), .rst(rst),
                .in_valid(a2_valid), .in_tag({a2_t, a2_k, neg, a2_last}),
                .num(mag), .den(std_mem[a2_t]),
                .out_valid(dq_valid[li]), .out_tag(dq_tag[li]), .q(dq_q[li])
            );
        end
    endgenerate

    // Scale, shift, round back to INT8 and write.
    logic [5:0]    o_t;
    logic [KW-1:0] o_k;
    assign o_t = dq_tag[0][DIV_TAG_W-1 -: 6];
    assign o_k = dq_tag[0][DIV_TAG_W-7 -: KW];

    always_ff @(posedge clk) begin
        wr_addr <= o_t;
        wr_lane <= '0;
        wr_data <= '0;
        for (int i = 0; i < LANES; i++) begin
            logic signed [63:0] norm, y;
            int e;
            e    = int'(o_k) * LANES + i;
            norm = dq_tag[i][1] ? -$signed({1'b0, dq_q[i]}) : $signed({1'b0, dq_q[i]});
            y    = sat16(((norm * gamma[e]) >>> `Q412_FRAC) + beta[e]);
            wr_lane[e]          <= 1'b1;
            wr_data[e*8 +: 8]   <= sat8(round_shift(y, OUT_SHIFT));
        end
        if (rst)
            wr_en <= 1'b0;
        else
            wr_en <= dq_valid[0];
    end

    // The last write of pass 2 is in the register stage after the divider.
    logic p2_last_r;
    always_ff @(posedge clk) begin
        if (rst)
            p2_last_r <= 1'b0;
        else
            p2_last_r <= dq_valid[0] && dq_tag[0][0];
    end
    assign p2_end = p2_last_r;

endmodule
