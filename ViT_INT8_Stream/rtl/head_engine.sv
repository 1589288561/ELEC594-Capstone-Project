`include "int8_params.vh"
`include "stream_params.vh"

// One attention head of one encoder block (heads are computed one after another; a pruned
// head is never started). Input: the LayerNorm1 output of the image (read row by row from
// the caller's buffer). Output: the 16 context columns of this head, written element by
// element to the caller's context buffer (columns 16*head .. 16*head+15).
//
// Phases, each a loop over the 50 token rows:
//   QKV    Q, K, V columns of this head: per cycle one column of each matrix (3 x 64 terms)
//          q = sat8(round_shift(x.Wq + bq, SH_QK)), k likewise, v with SH_V      50*16 cycles
//   SCORE  score[t][j] = q[t] . k[j], 5 keys per cycle (5 x 16 terms); keeps the row max  50*10
//   SUM    e = exp_lut[-clamp(round_shift(score - rowmax, SH_SCORE), -128, 0)], row sum  50*10
//   PROB   prob = min(((e << F_P) + sum/2) / sum, PROB_MAX), 5 dividers                  50*10
//   PV     ctx[t][c] = sat8(round_shift(prob[t] . v[:, c], SH_CTX)), one column (50 terms) 50*16
// plus the pipeline latency of each phase.
//
// Local memories: Q (50 x 16), K in 5 banks (key j in bank j % 5, row j / 5, so a SCORE
// cycle reads keys 5g .. 5g+4 together), V stored transposed (16 x 50, one column per row),
// the scores (500 words of 5 scores) and the probabilities (50 rows of 50).
module head_engine #(
    parameter WQ_FILE = "wq.mem",
    parameter BQ_FILE = "bq.mem",
    parameter WK_FILE = "wk.mem",
    parameter BK_FILE = "bk.mem",
    parameter WV_FILE = "wv.mem",
    parameter BV_FILE = "bv.mem"
) (
    input  logic              clk,
    input  logic              rst,
    input  logic              start,
    input  logic [1:0]        head,
    output logic              busy,
    output logic              done,

    // LayerNorm1 output buffer (read)
    output logic              rd_en,
    output logic [5:0]        rd_addr,
    input  logic [`ROW_W-1:0] rd_data,

    // context buffer (write one element)
    output logic              cw_en,
    output logic [5:0]        cw_row,
    output logic [5:0]        cw_lane,
    output logic [7:0]        cw_data
);

    `include "int8_math.vh"
    `include "exp_lut.vh"

    localparam int KEYS  = `SCORE_KEYS;            // 5
    localparam int NG    = `T / KEYS;              // 10 key groups per row
    localparam int HD    = `HEAD_DIM;              // 16
    localparam int QROW  = HD * 8;                 // 128
    localparam int VTROW = `T * 8;                 // 400
    localparam int SWORD = KEYS * `SCORE_W;        // 100
    localparam int PLANE = KEYS * 8;               // 40

    function automatic logic [2:0] bank_of(input logic [5:0] j);
        bank_of = 3'(j % KEYS);
    endfunction
    function automatic logic [3:0] row_of(input logic [5:0] j);
        row_of = 4'(j / KEYS);
    endfunction

    // ------------------------------------------------------------ control
    typedef enum logic [2:0] {H_IDLE, H_QKV, H_SCORE, H_SUM, H_PROB, H_PV} hstate_t;
    hstate_t st;

    logic [1:0] head_r;
    logic       iss_on;              // issuing the loop of the current phase
    logic [5:0] it;                  // row
    logic [3:0] ij;                  // key group (SCORE/SUM/PROB) or column (PV)
    logic [3:0] jmax;
    logic       last_issue;
    logic       qkv_done, score_end, sum_end, prob_end, pv_end;
    logic       qkv_start;

    assign jmax       = (st == H_PV) ? 4'(HD - 1) : 4'(NG - 1);
    assign last_issue = iss_on && (it == 6'(`T - 1)) && (ij == jmax);
    assign busy       = (st != H_IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            st        <= H_IDLE;
            iss_on    <= 1'b0;
            done      <= 1'b0;
            qkv_start <= 1'b0;
        end else begin
            done      <= 1'b0;
            qkv_start <= 1'b0;
            if (iss_on) begin
                if (ij == jmax) begin
                    ij <= '0;
                    if (it == 6'(`T - 1)) begin
                        it     <= '0;
                        iss_on <= 1'b0;
                    end else begin
                        it <= it + 6'd1;
                    end
                end else begin
                    ij <= ij + 4'd1;
                end
            end
            case (st)
                H_IDLE: if (start) begin
                    st        <= H_QKV;
                    head_r    <= head;
                    qkv_start <= 1'b1;
                end
                H_QKV: if (qkv_done) begin
                    st <= H_SCORE; iss_on <= 1'b1; it <= '0; ij <= '0;
                end
                H_SCORE: if (score_end) begin
                    st <= H_SUM; iss_on <= 1'b1; it <= '0; ij <= '0;
                end
                H_SUM: if (sum_end) begin
                    st <= H_PROB; iss_on <= 1'b1; it <= '0; ij <= '0;
                end
                H_PROB: if (prob_end) begin
                    st <= H_PV; iss_on <= 1'b1; it <= '0; ij <= '0;
                end
                H_PV: if (pv_end) begin
                    st   <= H_IDLE;
                    done <= 1'b1;
                end
                default: st <= H_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ local memories
    // Q: row t, element c
    logic             q_rd_en, q_wr_en;
    logic [5:0]       q_rd_addr, q_wr_addr;
    logic [QROW-1:0]  q_rd_data, q_wr_data;
    logic [HD-1:0]    q_wr_lane;
    row_ram #(.W(QROW), .DEPTH(`T)) u_qmem (
        .clk(clk), .rd_en(q_rd_en), .rd_addr(q_rd_addr), .rd_data(q_rd_data),
        .wr_en(q_wr_en), .wr_addr(q_wr_addr), .wr_lane(q_wr_lane), .wr_data(q_wr_data));

    // K: 5 banks of 10 rows
    logic             k_rd_en, k_wr_en;
    logic [3:0]       k_rd_addr, k_wr_addr;
    logic [2:0]       k_wr_bank;
    logic [QROW-1:0]  k_rd_data [0:KEYS-1];
    logic [QROW-1:0]  k_wr_data;
    logic [HD-1:0]    k_wr_lane;
    genvar b;
    generate
        for (b = 0; b < KEYS; b++) begin : g_kbank
            row_ram #(.W(QROW), .DEPTH(NG)) u_kmem (
                .clk(clk), .rd_en(k_rd_en), .rd_addr(k_rd_addr), .rd_data(k_rd_data[b]),
                .wr_en(k_wr_en && (k_wr_bank == 3'(b))), .wr_addr(k_wr_addr),
                .wr_lane(k_wr_lane), .wr_data(k_wr_data));
        end
    endgenerate

    // V transposed: row c, element t
    logic             vt_rd_en, vt_wr_en;
    logic [3:0]       vt_rd_addr, vt_wr_addr;
    logic [VTROW-1:0] vt_rd_data, vt_wr_data;
    logic [`T-1:0]    vt_wr_lane;
    row_ram #(.W(VTROW), .DEPTH(HD)) u_vtmem (
        .clk(clk), .rd_en(vt_rd_en), .rd_addr(vt_rd_addr), .rd_data(vt_rd_data),
        .wr_en(vt_wr_en), .wr_addr(vt_wr_addr), .wr_lane(vt_wr_lane), .wr_data(vt_wr_data));

    // scores: word t*10 + g holds score[t][5g .. 5g+4]
    logic             s_rd_en, s_wr_en;
    logic [8:0]       s_rd_addr, s_wr_addr;
    logic [SWORD-1:0] s_rd_data, s_wr_data;
    row_ram #(.W(SWORD), .DEPTH(`T * NG), .LANE_W(SWORD)) u_smem (
        .clk(clk), .rd_en(s_rd_en), .rd_addr(s_rd_addr), .rd_data(s_rd_data),
        .wr_en(s_wr_en), .wr_addr(s_wr_addr), .wr_lane(1'b1), .wr_data(s_wr_data));

    // probabilities: row t, lane g holds prob[t][5g .. 5g+4]
    logic             p_rd_en, p_wr_en;
    logic [5:0]       p_rd_addr, p_wr_addr;
    logic [VTROW-1:0] p_rd_data, p_wr_data;
    logic [NG-1:0]    p_wr_lane;
    row_ram #(.W(VTROW), .DEPTH(`T), .LANE_W(PLANE)) u_pmem (
        .clk(clk), .rd_en(p_rd_en), .rd_addr(p_rd_addr), .rd_data(p_rd_data),
        .wr_en(p_wr_en), .wr_addr(p_wr_addr), .wr_lane(p_wr_lane), .wr_data(p_wr_data));

    logic signed [`SCORE_W-1:0] rowmax [0:`T-1];
    logic        [`SUM_W-1:0]   rowsum [0:`T-1];

    // ------------------------------------------------------------ QKV
    logic                     qo_valid, ko_valid, vo_valid, qo_last, ko_last, vo_last;
    logic [5:0]               qo_row, ko_row, vo_row;
    logic [7:0]               qo_col, ko_col, vo_col;
    logic signed [`ACC_W-1:0] qo_acc, ko_acc, vo_acc;
    logic                     q_busy, k_busy, v_busy, k_done, v_done;
    logic                     k_rd_en_u, v_rd_en_u;
    logic [5:0]               k_rd_addr_u, v_rd_addr_u;

    // The three units run in lockstep on the same input row; the Q unit drives the read port.
    linear_engine #(.IN_DIM(`D), .COLS(1), .OUT_COLS(HD), .W_DEPTH(`D), .W_FILE(WQ_FILE), .B_FILE(BQ_FILE)) u_q (
        .clk(clk), .rst(rst), .start(qkv_start), .n_rows(6'(`T)), .col_base({2'b00, head_r, 4'b0000}),
        .busy(q_busy), .done(qkv_done),
        .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data),
        .out_valid(qo_valid), .out_row(qo_row), .out_col(qo_col), .out_last(qo_last), .out_acc(qo_acc));
    linear_engine #(.IN_DIM(`D), .COLS(1), .OUT_COLS(HD), .W_DEPTH(`D), .W_FILE(WK_FILE), .B_FILE(BK_FILE)) u_k (
        .clk(clk), .rst(rst), .start(qkv_start), .n_rows(6'(`T)), .col_base({2'b00, head_r, 4'b0000}),
        .busy(k_busy), .done(k_done),
        .rd_en(k_rd_en_u), .rd_addr(k_rd_addr_u), .rd_data(rd_data),
        .out_valid(ko_valid), .out_row(ko_row), .out_col(ko_col), .out_last(ko_last), .out_acc(ko_acc));
    linear_engine #(.IN_DIM(`D), .COLS(1), .OUT_COLS(HD), .W_DEPTH(`D), .W_FILE(WV_FILE), .B_FILE(BV_FILE)) u_v (
        .clk(clk), .rst(rst), .start(qkv_start), .n_rows(6'(`T)), .col_base({2'b00, head_r, 4'b0000}),
        .busy(v_busy), .done(v_done),
        .rd_en(v_rd_en_u), .rd_addr(v_rd_addr_u), .rd_data(rd_data),
        .out_valid(vo_valid), .out_row(vo_row), .out_col(vo_col), .out_last(vo_last), .out_acc(vo_acc));

    logic [3:0] qc;
    assign qc = qo_col[3:0];

    always_comb begin
        q_wr_en   = qo_valid;
        q_wr_addr = qo_row;
        q_wr_lane = HD'(1) << qc;
        q_wr_data = {HD{sat8(round_shift(qo_acc, `SH_QK))}};
        k_wr_en   = qo_valid;
        k_wr_bank = bank_of(qo_row);
        k_wr_addr = row_of(qo_row);
        k_wr_lane = HD'(1) << qc;
        k_wr_data = {HD{sat8(round_shift(ko_acc, `SH_QK))}};
        vt_wr_en   = qo_valid;
        vt_wr_addr = qc;
        vt_wr_lane = `T'(1) << qo_row;
        vt_wr_data = {`T{sat8(round_shift(vo_acc, `SH_V))}};
    end

    // ------------------------------------------------------------ SCORE
    // issue (t, g): read q[t] and keys 5g .. 5g+4
    logic       sc_iss;
    assign sc_iss    = iss_on && (st == H_SCORE);
    assign q_rd_en   = sc_iss;
    assign q_rd_addr = it;
    assign k_rd_en   = sc_iss;
    assign k_rd_addr = ij;

    logic       sc1_valid, sc1_last;
    logic [5:0] sc1_t;
    logic [3:0] sc1_g;
    always_ff @(posedge clk) begin
        sc1_t    <= it;
        sc1_g    <= ij;
        sc1_last <= last_issue;
        sc1_valid <= rst ? 1'b0 : sc_iss;
    end

    logic                     sd_valid [0:KEYS-1];
    logic [10:0]              sd_tag   [0:KEYS-1];
    logic signed [`ACC_W-1:0] sd_sum   [0:KEYS-1];
    generate
        for (b = 0; b < KEYS; b++) begin : g_score
            dot_pipe #(.N(HD), .ACC_W(`ACC_W), .TAG_W(11)) u_dot (
                .clk(clk), .rst(rst), .in_valid(sc1_valid), .in_tag({sc1_t, sc1_g, sc1_last}),
                .a(q_rd_data), .b(k_rd_data[b]),
                .out_valid(sd_valid[b]), .out_tag(sd_tag[b]), .sum(sd_sum[b]));
        end
    endgenerate

    // write the 5 scores; running row maximum
    logic signed [`SCORE_W-1:0] run_max;
    always_ff @(posedge clk) begin
        logic signed [`SCORE_W-1:0] m;
        logic [5:0] t;
        logic [3:0] g;
        t = sd_tag[0][10:5];
        g = sd_tag[0][4:1];
        m = sd_sum[0][`SCORE_W-1:0];
        for (int i = 1; i < KEYS; i++)
            if ($signed(sd_sum[i][`SCORE_W-1:0]) > m)
                m = sd_sum[i][`SCORE_W-1:0];
        if (sd_valid[0]) begin
            if (g != 4'd0 && run_max > m)
                m = run_max;
            run_max <= m;
            if (g == 4'(NG - 1))
                rowmax[t] <= m;
        end
    end

    always_comb begin
        s_wr_en   = sd_valid[0];
        s_wr_addr = 9'(sd_tag[0][10:5]) * 9'(NG) + 9'(sd_tag[0][4:1]);
        for (int i = 0; i < KEYS; i++)
            s_wr_data[i*`SCORE_W +: `SCORE_W] = sd_sum[i][`SCORE_W-1:0];
    end
    assign score_end = sd_valid[0] && sd_tag[0][0];

    // ------------------------------------------------------------ SUM and PROB
    // issue (t, g): read 5 scores; both phases recompute e from the score and the row max.
    logic       sp_iss;
    assign sp_iss    = iss_on && ((st == H_SUM) || (st == H_PROB));
    assign s_rd_en   = sp_iss;
    assign s_rd_addr = 9'(it) * 9'(NG) + 9'(ij);

    // stage a: scores arrive
    logic       ea_valid, ea_last, ea_prob;
    logic [5:0] ea_t;
    logic [3:0] ea_g;
    always_ff @(posedge clk) begin
        ea_t    <= it;
        ea_g    <= ij;
        ea_last <= last_issue;
        ea_prob <= (st == H_PROB);
        ea_valid <= rst ? 1'b0 : sp_iss;
    end

    // stage b: exp-table index = -clamp(round_shift(score - rowmax, SH_SCORE), -128, 0)
    logic       eb_valid, eb_last, eb_prob;
    logic [5:0] eb_t;
    logic [3:0] eb_g;
    logic [7:0] eb_idx [0:KEYS-1];
    always_ff @(posedge clk) begin
        for (int i = 0; i < KEYS; i++) begin
            logic signed [63:0] c;
            c = round_shift(64'($signed(s_rd_data[i*`SCORE_W +: `SCORE_W])) - 64'(rowmax[ea_t]), `SH_SCORE);
            if (c < -64'sd128) c = -64'sd128;
            if (c > 64'sd0)    c = 64'sd0;
            eb_idx[i] <= 8'(-c);
        end
        eb_t    <= ea_t;
        eb_g    <= ea_g;
        eb_last <= ea_last;
        eb_prob <= ea_prob;
        eb_valid <= rst ? 1'b0 : ea_valid;
    end

    // stage c: exp table
    logic             ec_valid, ec_last, ec_prob;
    logic [5:0]       ec_t;
    logic [3:0]       ec_g;
    logic [`EXP_W-1:0] ec_e [0:KEYS-1];
    always_ff @(posedge clk) begin
        for (int i = 0; i < KEYS; i++)
            ec_e[i] <= exp_lut_lookup(eb_idx[i]);
        ec_t    <= eb_t;
        ec_g    <= eb_g;
        ec_last <= eb_last;
        ec_prob <= eb_prob;
        ec_valid <= rst ? 1'b0 : eb_valid;
    end

    // SUM: accumulate the row sum
    logic [`SUM_W-1:0] run_sum;
    logic              sum_last_r;
    always_ff @(posedge clk) begin
        logic [`SUM_W-1:0] s;
        s = '0;
        for (int i = 0; i < KEYS; i++)
            s = s + `SUM_W'(ec_e[i]);
        if (ec_valid && !ec_prob) begin
            if (ec_g != 4'd0)
                s = s + run_sum;
            run_sum <= s;
            if (ec_g == 4'(NG - 1))
                rowsum[ec_t] <= s;
        end
        sum_last_r <= rst ? 1'b0 : (ec_valid && !ec_prob && ec_last);
    end
    assign sum_end = sum_last_r;

    // PROB: prob = min(((e << F_P) + sum/2) / sum, PROB_MAX)
    logic             pq_valid [0:KEYS-1];
    logic [10:0]      pq_tag   [0:KEYS-1];
    logic [`SM_DIV_Q-1:0] pq_q [0:KEYS-1];
    logic [`SUM_W-1:0] ec_sum;
    assign ec_sum = rowsum[ec_t];
    generate
        for (b = 0; b < KEYS; b++) begin : g_prob
            div_pipe #(.N_W(`SM_DIV_N), .D_W(`SM_DIV_D), .Q_W(`SM_DIV_Q), .TAG_W(11)) u_div (
                .clk(clk), .rst(rst),
                .in_valid(ec_valid && ec_prob), .in_tag({ec_t, ec_g, ec_last}),
                .num(`SM_DIV_N'((32'(ec_e[b]) << `F_P) + 32'(ec_sum >> 1))),
                .den(`SM_DIV_D'(ec_sum)),
                .out_valid(pq_valid[b]), .out_tag(pq_tag[b]), .q(pq_q[b]));
        end
    endgenerate

    always_comb begin
        logic [PLANE-1:0] grp;
        for (int i = 0; i < KEYS; i++)
            grp[i*8 +: 8] = (pq_q[i] > `SM_DIV_Q'(`PROB_MAX)) ? 8'(`PROB_MAX) : 8'(pq_q[i]);
        p_wr_en   = pq_valid[0];
        p_wr_addr = pq_tag[0][10:5];
        p_wr_lane = NG'(1) << pq_tag[0][4:1];
        p_wr_data = {NG{grp}};
    end
    assign prob_end = pq_valid[0] && pq_tag[0][0];

    // ------------------------------------------------------------ PV
    // issue (t, c): read prob[t] and column c of V
    logic pv_iss;
    assign pv_iss     = iss_on && (st == H_PV);
    assign p_rd_en    = pv_iss;
    assign p_rd_addr  = it;
    assign vt_rd_en   = pv_iss;
    assign vt_rd_addr = ij;

    logic       pv1_valid, pv1_last;
    logic [5:0] pv1_t;
    logic [3:0] pv1_c;
    always_ff @(posedge clk) begin
        pv1_t    <= it;
        pv1_c    <= ij;
        pv1_last <= last_issue;
        pv1_valid <= rst ? 1'b0 : pv_iss;
    end

    logic                     po_valid;
    logic [10:0]              po_tag;
    logic signed [`ACC_W-1:0] po_sum;
    dot_pipe #(.N(`T), .ACC_W(`ACC_W), .TAG_W(11)) u_pv (
        .clk(clk), .rst(rst), .in_valid(pv1_valid), .in_tag({pv1_t, pv1_c, pv1_last}),
        .a(p_rd_data), .b(vt_rd_data),
        .out_valid(po_valid), .out_tag(po_tag), .sum(po_sum));

    always_ff @(posedge clk) begin
        cw_row  <= po_tag[10:5];
        cw_lane <= {head_r, po_tag[4:1]};
        cw_data <= sat8(round_shift(po_sum, `SH_CTX));
        cw_en   <= rst ? 1'b0 : po_valid;
    end

    logic pv_last_r;
    always_ff @(posedge clk)
        pv_last_r <= rst ? 1'b0 : (po_valid && po_tag[0]);
    assign pv_end = pv_last_r;

endmodule
