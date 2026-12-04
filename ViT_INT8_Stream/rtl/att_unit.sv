`include "int8_params.vh"
`include "stream_params.vh"

// Attention of one head at a time, from the head slots filled by qkv_unit to the context
// buffer C. The 50 query rows flow through four stages, each working on a different row:
//
//   SCORE  score[t][j] = q[t] . k[j], KEYS keys per cycle (KEYS x 16-term dot products);
//          keeps the row maximum                                     ceil(50/KEYS) cycles/row
//   SUM    e = exp_lut[-clamp(round_shift(score - max, SH_SCORE), -128, 0)], row sum
//                                                                    ceil(50/KEYS) cycles/row
//   PROB   prob = min(((e << F_P) + sum/2) / sum, PROB_MAX), KEYS dividers
//                                                                    ceil(50/KEYS) cycles/row
//   PV     ctx[t][16h+c] = sat8(round_shift(prob[t] . v[:, c], SH_CTX)), PVC columns
//          (50-term dot products) per cycle                          ceil(16/PVC) cycles/row
//
// Between two stages a buffer of NRS rows lets a stage run ahead of the next one by a few
// rows, enough to cover the pipeline latency of the stages (dividers, adder trees), so
// every stage can work without pause and a head takes about 50 times the slowest stage.
// Every stage handles the rows in the same order (row after row, head after head), so the
// k-th row of the stream uses row slot k % NRS in every buffer; each stage keeps its own
// slot counter. SCORE starts the next head as soon as its slot is full, so consecutive
// heads (and images) follow each other through the stages.
//
// Head slots (NHS = 3): Q (50 x 16), K in KEYS banks (key j in bank j % KEYS), V stored
// transposed in PVC banks (column c in bank c % PVC). qkv_unit fills a slot while this
// unit reads the others, so Q/K/V of the next head never waits for the attention. The context buffer C gets a bank per image (first kept head); its
// completed-row count advances with the rows of the last kept head, so RES1 can follow
// row by row. An image without kept heads (null slot) gets an all-zero-count-full bank.
module att_unit #(
    parameter int KEYS   = 5,
    parameter int PVC    = 1,
    parameter int QC     = 1,
    parameter int META_W = 20
) (
    input  logic                    clk,
    input  logic                    rst,

    // head slots, written by qkv_unit
    output logic                    slot_free,
    input  logic                    slot_start,
    input  logic [META_W+4:0]       slot_meta,
    input  logic                    slot_done,
    input  logic                    w_en,
    input  logic [5:0]              w_row,
    input  logic [3:0]              w_col,
    input  logic [QC-1:0]           w_lanes,
    input  logic [QC*8-1:0]         w_q,
    input  logic [QC*8-1:0]         w_k,
    input  logic [QC*8-1:0]         w_v,

    // context buffer C (producer port)
    input  logic                    c_ready,
    input  logic                    c_ptr,
    output logic                    c_alloc,
    output logic [META_W-1:0]       c_meta,
    output logic                    c_we,
    output logic                    c_bank,
    output logic [5:0]              c_row,
    output logic [`D-1:0]           c_lane,
    output logic [`ROW_W-1:0]       c_data,
    output logic                    c_row_done,
    output logic                    c_row_done_bank,
    output logic                    c_set_full,
    output logic                    c_set_full_bank
);

    `include "int8_math.vh"
    `include "exp_lut.vh"

    localparam int SMETA_W = META_W + 5;
    localparam int HD   = `HEAD_DIM;                    // 16
    localparam int NGS  = (`T + KEYS - 1) / KEYS;       // key groups per row
    localparam int NGV  = (HD + PVC - 1) / PVC;         // column groups per row (PV)
    localparam int QROW = HD * 8;                       // 128
    localparam int PROW = `T * 8;                       // 400
    localparam int SW   = KEYS * `SCORE_W;
    localparam int EWD  = KEYS * `EXP_W;
    localparam int NRS  = 4;                            // row slots between two stages
    localparam int NHS  = 3;                            // head slots
    localparam int TG_W = 2 + 6 + 6 + 1;                // row slot, row, group, row last
    localparam int VT_W = 6 + 6 + 1 + 1;                // row, group, row last, head last

    localparam logic [1:0] FREE = 2'd0, BUSY = 2'd1, FULL = 2'd2;

    // ================================================================ head slots
    logic [1:0]         sstate [0:NHS-1];
    logic [SMETA_W-1:0] smeta  [0:NHS-1];
    logic               sc_seen [0:NHS-1];              // SCORE has taken this slot
    logic [1:0]         wp, fill_slot;

    function automatic logic [1:0] nhs(input logic [1:0] x);
        nhs = (int'(x) == NHS - 1) ? 2'd0 : x + 2'd1;
    endfunction

    assign slot_free = (sstate[wp] == FREE);

    logic [QROW-1:0] qm [0:NHS*`T-1];
    logic [QROW-1:0] km [0:KEYS-1][0:NHS*NGS-1];
    logic [PROW-1:0] vt [0:PVC-1][0:NHS*NGV-1];

    always_ff @(posedge clk) begin
        if (w_en)
            for (int c = 0; c < QC; c++)
                if (w_lanes[c]) begin
                    int col, kb, ka, vb, va;
                    col = int'(w_col) + c;
                    kb  = int'(w_row) % KEYS;
                    ka  = int'(fill_slot) * NGS + int'(w_row) / KEYS;
                    vb  = col % PVC;
                    va  = int'(fill_slot) * NGV + col / PVC;
                    qm[int'(fill_slot) * `T + int'(w_row)][col*8 +: 8] <= w_q[c*8 +: 8];
                    km[kb][ka][col*8 +: 8]                             <= w_k[c*8 +: 8];
                    vt[vb][va][int'(w_row)*8 +: 8]                     <= w_v[c*8 +: 8];
                end
    end

    // ================================================================ row buffers
    logic [SW-1:0]              sm [0:NRS*NGS-1]; // scores, word = KEYS scores
    logic [EWD-1:0]             em [0:NRS*NGS-1]; // exp values
    logic [PROW-1:0]            pr [0:NRS-1];     // probabilities, one row per slot
    logic signed [`SCORE_W-1:0] rowmax [0:NRS-1];
    logic [`SUM_W-1:0]          rowsum [0:NRS-1];
    logic [1:0]                 sbs [0:NRS-1], ebs [0:NRS-1], pbs [0:NRS-1];
    logic [1:0]                 sc_s, su_s, pb_s, pv_s;   // row slot of each stage (mod NRS = 4)

    // ================================================================ stage control
    // SCORE
    logic       sc_job, sc_act;
    logic [1:0] sc_ptr;
    logic [5:0] sc_row, sc_g;
    // SUM
    logic       su_act;
    logic [5:0] su_row, su_g;
    // PROB
    logic       pb_act;
    logic [5:0] pb_row, pb_g;
    // PV
    logic       pv_job, pv_act, pv_null, pv_last_head;
    logic [1:0] pv_ptr;
    logic [1:0] pv_head;
    logic       pv_bank;
    logic [5:0] pv_row, pv_cg;

    // events from the result side of the stages
    logic sc_res_rl, su_res_rl, pb_res_rl, pv_res_jl;
    logic [1:0] sc_res_p, su_res_p, pb_res_p;

    // PV job start (combinational)
    logic [SMETA_W-1:0] pvm;
    logic pv_take, pv_need_alloc;
    assign pvm           = smeta[pv_ptr];
    assign pv_need_alloc = pvm[2];                                   // first kept head (or null)
    assign pv_take       = !pv_job && !pv_null && (sstate[pv_ptr] == FULL) && (!pv_need_alloc || c_ready);
    assign c_alloc       = pv_take && pv_need_alloc;
    assign c_meta        = pvm[SMETA_W-1 -: META_W];

    wire sc_issue = sc_act;
    wire su_issue = su_act;
    wire pb_issue = pb_act;
    wire pv_issue = pv_act;
    wire sc_glast = (sc_g == 6'(NGS - 1));
    wire su_glast = (su_g == 6'(NGS - 1));
    wire pb_glast = (pb_g == 6'(NGS - 1));
    wire pv_glast = (pv_cg == 6'(NGV - 1));

    always_ff @(posedge clk) begin
        if (rst) begin
            wp      <= '0;
            sc_job  <= 1'b0; sc_ptr <= '0; sc_act <= 1'b0; sc_row <= '0; sc_g <= '0; sc_s <= '0;
            su_act  <= 1'b0; su_row <= '0; su_g   <= '0; su_s <= '0;
            pb_act  <= 1'b0; pb_row <= '0; pb_g   <= '0; pb_s <= '0;
            pv_job  <= 1'b0; pv_ptr <= '0; pv_act <= 1'b0; pv_null <= 1'b0; pv_row <= '0; pv_cg <= '0; pv_s <= '0;
            for (int s = 0; s < NHS; s++) begin
                sstate[s]  <= FREE;
                sc_seen[s] <= 1'b0;
            end
            for (int s = 0; s < NRS; s++) begin
                sbs[s]     <= FREE;
                ebs[s]     <= FREE;
                pbs[s]     <= FREE;
            end
        end else begin
            // ---------------------------------------------------- head slots
            if (slot_start) begin
                sstate[wp]  <= BUSY;
                smeta[wp]   <= slot_meta;
                sc_seen[wp] <= 1'b0;
                fill_slot   <= wp;
                wp          <= nhs(wp);
            end
            if (slot_done)
                sstate[fill_slot] <= FULL;

            // ---------------------------------------------------- SCORE
            if (!sc_job) begin
                if (sstate[sc_ptr] == FULL && !sc_seen[sc_ptr]) begin
                    if (smeta[sc_ptr][0]) begin                  // null slot: nothing to compute
                        sc_seen[sc_ptr] <= 1'b1;
                        sc_ptr          <= nhs(sc_ptr);
                    end else begin
                        sc_job <= 1'b1;
                        sc_row <= '0;
                        sc_act <= 1'b0;
                    end
                end
            end else if (!sc_act) begin
                if (sbs[sc_s] == FREE) begin
                    sc_act    <= 1'b1;
                    sc_g      <= '0;
                    sbs[sc_s] <= BUSY;
                end
            end else begin
                if (sc_glast) begin
                    sc_g <= '0;
                    sc_s <= sc_s + 2'd1;
                    if (sc_row == 6'(`T - 1)) begin
                        sc_act          <= 1'b0;
                        sc_job          <= 1'b0;
                        sc_seen[sc_ptr] <= 1'b1;
                        sc_ptr          <= nhs(sc_ptr);
                    end else begin
                        sc_row <= sc_row + 6'd1;
                        if (sbs[sc_s + 2'd1] == FREE)
                            sbs[sc_s + 2'd1] <= BUSY;
                        else
                            sc_act <= 1'b0;
                    end
                end else begin
                    sc_g <= sc_g + 6'd1;
                end
            end
            if (sc_res_rl)
                sbs[sc_res_p] <= FULL;

            // ---------------------------------------------------- SUM
            if (!su_act) begin
                if (sbs[su_s] == FULL && ebs[su_s] == FREE) begin
                    su_act    <= 1'b1;
                    su_g      <= '0;
                    ebs[su_s] <= BUSY;
                end
            end else begin
                if (su_glast) begin
                    su_g      <= '0;
                    sbs[su_s] <= FREE;                          // last score word read
                    su_s      <= su_s + 2'd1;
                    su_row    <= (su_row == 6'(`T - 1)) ? 6'd0 : su_row + 6'd1;
                    if (sbs[su_s + 2'd1] == FULL && ebs[su_s + 2'd1] == FREE)
                        ebs[su_s + 2'd1] <= BUSY;
                    else
                        su_act <= 1'b0;
                end else begin
                    su_g <= su_g + 6'd1;
                end
            end
            if (su_res_rl)
                ebs[su_res_p] <= FULL;

            // ---------------------------------------------------- PROB
            if (!pb_act) begin
                if (ebs[pb_s] == FULL && pbs[pb_s] == FREE) begin
                    pb_act    <= 1'b1;
                    pb_g      <= '0;
                    pbs[pb_s] <= BUSY;
                end
            end else begin
                if (pb_glast) begin
                    pb_g      <= '0;
                    ebs[pb_s] <= FREE;                          // last exp word read
                    pb_s      <= pb_s + 2'd1;
                    pb_row    <= (pb_row == 6'(`T - 1)) ? 6'd0 : pb_row + 6'd1;
                    if (ebs[pb_s + 2'd1] == FULL && pbs[pb_s + 2'd1] == FREE)
                        pbs[pb_s + 2'd1] <= BUSY;
                    else
                        pb_act <= 1'b0;
                end else begin
                    pb_g <= pb_g + 6'd1;
                end
            end
            if (pb_res_rl)
                pbs[pb_res_p] <= FULL;

            // ---------------------------------------------------- PV
            if (pv_null) begin                                  // second cycle of a null slot
                pv_null        <= 1'b0;
                sstate[pv_ptr] <= FREE;
                pv_ptr         <= nhs(pv_ptr);
            end else if (pv_take) begin
                if (c_alloc)
                    pv_bank <= c_ptr;
                if (pvm[0]) begin
                    pv_null <= 1'b1;
                end else begin
                    pv_job       <= 1'b1;
                    pv_row       <= '0;
                    pv_act       <= 1'b0;
                    pv_head      <= pvm[4:3];
                    pv_last_head <= pvm[1];
                end
            end else if (pv_job) begin
                if (!pv_act) begin
                    if (pv_row != 6'(`T) && pbs[pv_s] == FULL) begin
                        pv_act <= 1'b1;
                        pv_cg  <= '0;
                    end
                end else begin
                    if (pv_glast) begin
                        pv_cg     <= '0;
                        pbs[pv_s] <= FREE;                      // probability row read
                        pv_s      <= pv_s + 2'd1;
                        pv_row    <= pv_row + 6'd1;             // T means: all rows issued
                        if (pv_row == 6'(`T - 1) || pbs[pv_s + 2'd1] != FULL)
                            pv_act <= 1'b0;
                    end else begin
                        pv_cg <= pv_cg + 6'd1;
                    end
                end
                if (pv_res_jl) begin                            // last result of the head
                    pv_job         <= 1'b0;
                    sstate[pv_ptr] <= FREE;
                    pv_ptr         <= nhs(pv_ptr);
                end
            end
        end
    end

    assign c_set_full      = pv_null;
    assign c_set_full_bank = pv_bank;

    // ================================================================ SCORE datapath
    logic [QROW-1:0] sc_q;
    logic [QROW-1:0] sc_k [0:KEYS-1];
    logic            s1_valid;
    logic [TG_W-1:0] s1_tag;
    always_ff @(posedge clk) begin
        sc_q <= qm[int'(sc_ptr) * `T + int'(sc_row)];
        for (int b = 0; b < KEYS; b++)
            sc_k[b] <= km[b][int'(sc_ptr) * NGS + int'(sc_g)];
        s1_tag   <= {sc_s, sc_row, sc_g, sc_glast};
        s1_valid <= rst ? 1'b0 : sc_issue;
    end

    logic                     sd_valid [0:KEYS-1];
    logic [TG_W-1:0]          sd_tag   [0:KEYS-1];
    logic signed [`ACC_W-1:0] sd_sum   [0:KEYS-1];
    genvar b;
    generate
        for (b = 0; b < KEYS; b++) begin : g_score
            dot_pipe #(.N(HD), .ACC_W(`ACC_W), .TAG_W(TG_W)) u_dot (
                .clk(clk), .rst(rst), .in_valid(s1_valid), .in_tag(s1_tag),
                .a(sc_q), .b(sc_k[b]),
                .out_valid(sd_valid[b]), .out_tag(sd_tag[b]), .sum(sd_sum[b]));
        end
    endgenerate

    logic signed [`SCORE_W-1:0] run_max;
    always_ff @(posedge clk) begin
        logic signed [`SCORE_W-1:0] m;
        logic [1:0] p;
        logic [5:0] g;
        logic [SW-1:0] word;
        p = sd_tag[0][TG_W-1 -: 2];
        g = sd_tag[0][TG_W-9 -: 6];
        m = run_max;
        for (int i = 0; i < KEYS; i++) begin
            logic signed [`SCORE_W-1:0] s;
            s = sd_sum[i][`SCORE_W-1:0];
            word[i*`SCORE_W +: `SCORE_W] = s;
            if (int'(g) * KEYS + i < `T)
                if ((g == 6'd0 && i == 0) || s > m)
                    m = s;
        end
        if (sd_valid[0]) begin
            sm[int'(p) * NGS + int'(g)] <= word;
            run_max <= m;
            if (sd_tag[0][0])
                rowmax[p] <= m;
        end
        sc_res_rl <= rst ? 1'b0 : (sd_valid[0] && sd_tag[0][0]);
        sc_res_p  <= p;
    end

    // ================================================================ SUM datapath
    logic            ua_valid;
    logic [TG_W-1:0] ua_tag;
    logic [SW-1:0]   ua_s;
    always_ff @(posedge clk) begin
        ua_s     <= sm[int'(su_s) * NGS + int'(su_g)];
        ua_tag   <= {su_s, su_row, su_g, su_glast};
        ua_valid <= rst ? 1'b0 : su_issue;
    end

    // exp-table index of each lane (invalid lanes of a short last group: index 128 -> e = 0)
    function automatic logic [7:0] exp_index(input logic signed [`SCORE_W-1:0] s,
                                             input logic signed [`SCORE_W-1:0] mx);
        logic signed [63:0] c;
        c = round_shift(64'(s) - 64'(mx), `SH_SCORE);
        if (c < -64'sd128) c = -64'sd128;
        if (c > 64'sd0)    c = 64'sd0;
        exp_index = 8'(-c);
    endfunction

    logic            ub_valid;
    logic [TG_W-1:0] ub_tag;
    logic [7:0]      ub_idx [0:KEYS-1];
    logic [KEYS-1:0] ub_ok;
    always_ff @(posedge clk) begin
        logic [1:0] p;
        logic [5:0] g;
        p = ua_tag[TG_W-1 -: 2];
        g = ua_tag[TG_W-9 -: 6];
        for (int i = 0; i < KEYS; i++) begin
            ub_idx[i] <= exp_index(ua_s[i*`SCORE_W +: `SCORE_W], rowmax[p]);
            ub_ok[i]  <= (int'(g) * KEYS + i < `T);
        end
        ub_tag   <= ua_tag;
        ub_valid <= rst ? 1'b0 : ua_valid;
    end

    logic [`SUM_W-1:0] run_sum;
    always_ff @(posedge clk) begin
        logic [1:0] p;
        logic [5:0] g;
        logic [EWD-1:0] word;
        logic [`SUM_W-1:0] s;
        p = ub_tag[TG_W-1 -: 2];
        g = ub_tag[TG_W-9 -: 6];
        s = (g == 6'd0) ? '0 : run_sum;
        for (int i = 0; i < KEYS; i++) begin
            logic [`EXP_W-1:0] e;
            e = ub_ok[i] ? exp_lut_lookup(ub_idx[i]) : '0;
            word[i*`EXP_W +: `EXP_W] = e;
            s = s + `SUM_W'(e);
        end
        if (ub_valid) begin
            em[int'(p) * NGS + int'(g)] <= word;
            run_sum <= s;
            if (ub_tag[0])
                rowsum[p] <= s;
        end
        su_res_rl <= rst ? 1'b0 : (ub_valid && ub_tag[0]);
        su_res_p  <= p;
    end

    // ================================================================ PROB datapath
    logic            pa_valid;
    logic [TG_W-1:0] pa_tag;
    logic [EWD-1:0]  pa_e;
    always_ff @(posedge clk) begin
        pa_e     <= em[int'(pb_s) * NGS + int'(pb_g)];
        pa_tag   <= {pb_s, pb_row, pb_g, pb_glast};
        pa_valid <= rst ? 1'b0 : pb_issue;
    end

    logic [`SUM_W-1:0]    pa_sum;
    assign pa_sum = rowsum[pa_tag[TG_W-1 -: 2]];

    logic                 pq_valid [0:KEYS-1];
    logic [TG_W-1:0]      pq_tag   [0:KEYS-1];
    logic [`SM_DIV_Q-1:0] pq_q     [0:KEYS-1];
    generate
        for (b = 0; b < KEYS; b++) begin : g_prob
            div_pipe #(.N_W(`SM_DIV_N), .D_W(`SM_DIV_D), .Q_W(`SM_DIV_Q), .TAG_W(TG_W)) u_div (
                .clk(clk), .rst(rst), .in_valid(pa_valid), .in_tag(pa_tag),
                .num(`SM_DIV_N'((32'(pa_e[b*`EXP_W +: `EXP_W]) << `F_P) + 32'(pa_sum >> 1))),
                .den(`SM_DIV_D'(pa_sum)),
                .out_valid(pq_valid[b]), .out_tag(pq_tag[b]), .q(pq_q[b]));
        end
    endgenerate

    always_ff @(posedge clk) begin
        logic [1:0] p;
        logic [5:0] g;
        p = pq_tag[0][TG_W-1 -: 2];
        g = pq_tag[0][TG_W-9 -: 6];
        if (pq_valid[0])
            for (int i = 0; i < KEYS; i++)
                if (int'(g) * KEYS + i < `T)
                    pr[p][(int'(g) * KEYS + i)*8 +: 8] <=
                        (pq_q[i] > `SM_DIV_Q'(`PROB_MAX)) ? 8'(`PROB_MAX) : 8'(pq_q[i]);
        pb_res_rl <= rst ? 1'b0 : (pq_valid[0] && pq_tag[0][0]);
        pb_res_p  <= p;
    end

    // ================================================================ PV datapath
    logic [PROW-1:0] pv_p;
    logic [PROW-1:0] pv_v [0:PVC-1];
    logic            v1_valid;
    logic [VT_W-1:0] v1_tag;                    // {row, group, row last, head last}
    always_ff @(posedge clk) begin
        pv_p <= pr[pv_s];
        for (int k = 0; k < PVC; k++)
            pv_v[k] <= vt[k][int'(pv_ptr) * NGV + int'(pv_cg)];
        v1_tag   <= {pv_row, pv_cg, pv_glast, pv_glast && (pv_row == 6'(`T - 1))};
        v1_valid <= rst ? 1'b0 : pv_issue;
    end

    logic                     vo_valid [0:PVC-1];
    logic [VT_W-1:0]          vo_tag   [0:PVC-1];
    logic signed [`ACC_W-1:0] vo_sum   [0:PVC-1];
    generate
        for (b = 0; b < PVC; b++) begin : g_pv
            dot_pipe #(.N(`T), .ACC_W(`ACC_W), .TAG_W(VT_W)) u_dot (
                .clk(clk), .rst(rst), .in_valid(v1_valid), .in_tag(v1_tag),
                .a(pv_p), .b(pv_v[b]),
                .out_valid(vo_valid[b]), .out_tag(vo_tag[b]), .sum(vo_sum[b]));
        end
    endgenerate

    always_ff @(posedge clk) begin
        logic [5:0] t, g;
        t = vo_tag[0][VT_W-1 -: 6];
        g = vo_tag[0][VT_W-7 -: 6];
        c_row  <= t;
        c_bank <= pv_bank;
        c_lane <= '0;
        c_data <= '0;
        for (int k = 0; k < PVC; k++)
            if (int'(g) * PVC + k < HD) begin
                int lane;
                lane = int'(pv_head) * HD + int'(g) * PVC + k;
                c_lane[lane]          <= 1'b1;
                c_data[lane*8 +: 8]   <= sat8(round_shift(vo_sum[k], `SH_CTX));
            end
        c_row_done_bank <= pv_bank;
        if (rst) begin
            c_we       <= 1'b0;
            c_row_done <= 1'b0;
            pv_res_jl  <= 1'b0;
        end else begin
            c_we       <= vo_valid[0];
            c_row_done <= vo_valid[0] && vo_tag[0][1] && pv_last_head;
            pv_res_jl  <= vo_valid[0] && vo_tag[0][0];
        end
    end

endmodule
