`include "int8_params.vh"
`include "stream_params.vh"

// One pre-norm encoder block:
//   x   = x + Attention(LayerNorm1(x))
//   out = x + FC2(GELU(FC1(LayerNorm2(x))))
//
// The block is a chain of units that all run at the same time, each on its own image or
// head, connected by ping-pong buffers (pp_buf, two images each):
//
//   rows in -> X -> LN1 -> H1 -> QKV -> [2 head slots] -> ATT -> C -> RES1 -> R1 -> LN2 -> H2
//              |                                                       ^      |
//              +-------------------------------------------------------+      +--> FC2 (residual)
//   H2 -> FC1 -> G -> FC2 -> Y -> rows out
//
// A unit starts on token t as soon as the previous unit has written it (row counts of the
// buffers), so the tokens of an image flow through LN1, RES1, LN2, FC1, FC2 one after
// another; Q/K/V of the next head is computed while the attention of the current head runs;
// the next image enters as soon as a buffer bank is free. Heads pruned by head_mask are not
// computed (their context columns count as 0).
//
// Parallelism (columns or keys per cycle) of every unit is a parameter, chosen per block by
// python/alloc_search.py so that the units take about the same time per image.
// MEM_DIR: folder with this block's ROM files (python/export_rtl_data.py).
module encoder_block #(
    parameter     MEM_DIR = "./mem/block1",
    parameter int QC      = 1,      // Q/K/V: columns of each matrix per cycle
    parameter int KEYS    = 5,      // scores (keys) per cycle, softmax lanes
    parameter int PVC     = 1,      // P.V: columns per cycle
    parameter int F1C     = 2,      // FC1: columns per cycle
    parameter int F2C     = 1       // FC2: columns per cycle
) (
    input  logic              clk,
    input  logic              rst,
    input  logic [`HEADS-1:0] head_mask,     // bit h = 1: head h is kept

    input  logic              in_valid,
    output logic              in_ready,
    input  logic [15:0]       in_id,
    input  logic [`ROW_W-1:0] in_data,

    output logic              out_valid,
    input  logic              out_ready,
    output logic [15:0]       out_id,
    output logic [`ROW_W-1:0] out_data
);

    `include "int8_math.vh"
    `include "gelu_lut.vh"

    localparam int MW = 16 + `HEADS;      // image tag: {id, head mask}

    // ================================================================ buffers
    // producer side
    logic          x_pr, x_al, x_we, x_rd_done;
    logic [1:0]    x_pp, x_wb, x_rdb, in_bank;
    logic [MW-1:0] x_pm;
    logic [5:0]    x_wr;
    logic [`D-1:0] x_wl;
    logic [`ROW_W-1:0] x_wd;
    // consumer side: port 0 = LN1, port 1 = RES1
    logic [1:0]          x_cv;
    wire  [1:0]          x_re, x_rel;      // bits driven by different units
    logic [13:0]         x_cr;
    logic [2*MW-1:0]     x_cm;
    wire  [11:0]         x_rr;
    logic [2*`ROW_W-1:0] x_rdat;

    // X keeps an image until RES1 has used it (the whole attention), so it has 3 banks
    pp_buf #(.W(`ROW_W), .META_W(MW), .NCONS(2), .NBANK(3)) u_x (
        .clk(clk), .rst(rst),
        .p_ready(x_pr), .p_ptr(x_pp), .p_alloc(x_al), .p_meta(x_pm),
        .wr_en(x_we), .wr_bank(x_wb), .wr_row(x_wr), .wr_lane(x_wl), .wr_data(x_wd),
        .row_done(x_rd_done), .row_done_bank(x_rdb), .set_full(1'b0), .set_full_bank(2'b0),
        .c_valid(x_cv), .c_rows(x_cr), .c_meta(x_cm),
        .rd_en(x_re), .rd_row(x_rr), .rd_data(x_rdat), .c_release(x_rel));

    // H1: LN1 -> QKV
    logic          h1_pr, h1_pp, h1_al, h1_we, h1_wb, h1_rdone, h1_rdb;
    logic [MW-1:0] h1_pm, h1_cm;
    logic [5:0]    h1_wr, h1_rr;
    logic [`D-1:0] h1_wl;
    logic [`ROW_W-1:0] h1_wd, h1_rdat;
    logic          h1_cv, h1_re, h1_rel;
    logic [6:0]    h1_cr;
    pp_buf #(.W(`ROW_W), .META_W(MW), .NCONS(1)) u_h1 (
        .clk(clk), .rst(rst),
        .p_ready(h1_pr), .p_ptr(h1_pp), .p_alloc(h1_al), .p_meta(h1_pm),
        .wr_en(h1_we), .wr_bank(h1_wb), .wr_row(h1_wr), .wr_lane(h1_wl), .wr_data(h1_wd),
        .row_done(h1_rdone), .row_done_bank(h1_rdb), .set_full(1'b0), .set_full_bank(1'b0),
        .c_valid(h1_cv), .c_rows(h1_cr), .c_meta(h1_cm),
        .rd_en(h1_re), .rd_row(h1_rr), .rd_data(h1_rdat), .c_release(h1_rel));

    // C: ATT -> RES1
    logic          c_pr, c_pp, c_al, c_we, c_wb, c_rdone, c_rdb, c_sf, c_sfb;
    logic [MW-1:0] c_pm, c_cm;
    logic [5:0]    c_wr, c_rr;
    logic [`D-1:0] c_wl;
    logic [`ROW_W-1:0] c_wd, c_rdat;
    logic          c_cv, c_re, c_rel;
    logic [6:0]    c_cr;
    pp_buf #(.W(`ROW_W), .META_W(MW), .NCONS(1)) u_c (
        .clk(clk), .rst(rst),
        .p_ready(c_pr), .p_ptr(c_pp), .p_alloc(c_al), .p_meta(c_pm),
        .wr_en(c_we), .wr_bank(c_wb), .wr_row(c_wr), .wr_lane(c_wl), .wr_data(c_wd),
        .row_done(c_rdone), .row_done_bank(c_rdb), .set_full(c_sf), .set_full_bank(c_sfb),
        .c_valid(c_cv), .c_rows(c_cr), .c_meta(c_cm),
        .rd_en(c_re), .rd_row(c_rr), .rd_data(c_rdat), .c_release(c_rel));

    // R1: RES1 -> LN2 (port 0), FC2 residual (port 1)
    logic          r1_pr, r1_pp, r1_al, r1_we, r1_wb, r1_rdone, r1_rdb;
    logic [MW-1:0] r1_pm;
    logic [5:0]    r1_wr;
    logic [`D-1:0] r1_wl;
    logic [`ROW_W-1:0] r1_wd;
    logic [1:0]          r1_cv;
    wire  [1:0]          r1_re, r1_rel;
    logic [13:0]         r1_cr;
    logic [2*MW-1:0]     r1_cm;
    wire  [11:0]         r1_rr;
    logic [2*`ROW_W-1:0] r1_rdat;
    pp_buf #(.W(`ROW_W), .META_W(MW), .NCONS(2)) u_r1 (
        .clk(clk), .rst(rst),
        .p_ready(r1_pr), .p_ptr(r1_pp), .p_alloc(r1_al), .p_meta(r1_pm),
        .wr_en(r1_we), .wr_bank(r1_wb), .wr_row(r1_wr), .wr_lane(r1_wl), .wr_data(r1_wd),
        .row_done(r1_rdone), .row_done_bank(r1_rdb), .set_full(1'b0), .set_full_bank(1'b0),
        .c_valid(r1_cv), .c_rows(r1_cr), .c_meta(r1_cm),
        .rd_en(r1_re), .rd_row(r1_rr), .rd_data(r1_rdat), .c_release(r1_rel));

    // H2: LN2 -> FC1
    logic          h2_pr, h2_pp, h2_al, h2_we, h2_wb, h2_rdone, h2_rdb;
    logic [MW-1:0] h2_pm, h2_cm;
    logic [5:0]    h2_wr, h2_rr;
    logic [`D-1:0] h2_wl;
    logic [`ROW_W-1:0] h2_wd, h2_rdat;
    logic          h2_cv, h2_re, h2_rel;
    logic [6:0]    h2_cr;
    pp_buf #(.W(`ROW_W), .META_W(MW), .NCONS(1)) u_h2 (
        .clk(clk), .rst(rst),
        .p_ready(h2_pr), .p_ptr(h2_pp), .p_alloc(h2_al), .p_meta(h2_pm),
        .wr_en(h2_we), .wr_bank(h2_wb), .wr_row(h2_wr), .wr_lane(h2_wl), .wr_data(h2_wd),
        .row_done(h2_rdone), .row_done_bank(h2_rdb), .set_full(1'b0), .set_full_bank(1'b0),
        .c_valid(h2_cv), .c_rows(h2_cr), .c_meta(h2_cm),
        .rd_en(h2_re), .rd_row(h2_rr), .rd_data(h2_rdat), .c_release(h2_rel));

    // G: FC1 + GELU -> FC2
    logic          g_pr, g_pp, g_al, g_we, g_wb, g_rdone, g_rdb;
    logic [MW-1:0] g_pm, g_cm;
    logic [5:0]    g_wr, g_rr;
    logic [`DFF-1:0] g_wl;
    logic [`GROW_W-1:0] g_wd, g_rdat;
    logic          g_cv, g_re, g_rel;
    logic [6:0]    g_cr;
    pp_buf #(.W(`GROW_W), .META_W(MW), .NCONS(1)) u_g (
        .clk(clk), .rst(rst),
        .p_ready(g_pr), .p_ptr(g_pp), .p_alloc(g_al), .p_meta(g_pm),
        .wr_en(g_we), .wr_bank(g_wb), .wr_row(g_wr), .wr_lane(g_wl), .wr_data(g_wd),
        .row_done(g_rdone), .row_done_bank(g_rdb), .set_full(1'b0), .set_full_bank(1'b0),
        .c_valid(g_cv), .c_rows(g_cr), .c_meta(g_cm),
        .rd_en(g_re), .rd_row(g_rr), .rd_data(g_rdat), .c_release(g_rel));

    // Y: FC2 + residual -> rows out
    logic          y_pr, y_pp, y_al, y_we, y_wb, y_rdone, y_rdb;
    logic [MW-1:0] y_pm, y_cm;
    logic [5:0]    y_wr, y_rr;
    logic [`D-1:0] y_wl;
    logic [`ROW_W-1:0] y_wd, y_rdat;
    logic          y_cv, y_re, y_rel;
    logic [6:0]    y_cr;
    pp_buf #(.W(`ROW_W), .META_W(MW), .NCONS(1)) u_y (
        .clk(clk), .rst(rst),
        .p_ready(y_pr), .p_ptr(y_pp), .p_alloc(y_al), .p_meta(y_pm),
        .wr_en(y_we), .wr_bank(y_wb), .wr_row(y_wr), .wr_lane(y_wl), .wr_data(y_wd),
        .row_done(y_rdone), .row_done_bank(y_rdb), .set_full(1'b0), .set_full_bank(1'b0),
        .c_valid(y_cv), .c_rows(y_cr), .c_meta(y_cm),
        .rd_en(y_re), .rd_row(y_rr), .rd_data(y_rdat), .c_release(y_rel));

    // ================================================================ IN: rows -> X
    logic [5:0] in_cnt;
    wire        in_fire = in_valid && in_ready;

    assign in_ready  = (in_cnt == 6'd0) ? x_pr : 1'b1;
    assign x_al      = in_fire && (in_cnt == 6'd0);
    assign x_pm      = {in_id, head_mask};
    assign x_we      = in_fire;
    assign x_wb      = (in_cnt == 6'd0) ? x_pp : in_bank;
    assign x_wr      = in_cnt;
    assign x_wl      = '1;
    assign x_wd      = in_data;
    assign x_rd_done = in_fire;
    assign x_rdb     = x_wb;

    always_ff @(posedge clk) begin
        if (rst) begin
            in_cnt <= '0;
        end else if (in_fire) begin
            if (in_cnt == 6'd0)
                in_bank <= x_pp;
            in_cnt <= (in_cnt == 6'(`T - 1)) ? 6'd0 : in_cnt + 6'd1;
        end
    end

    // ================================================================ LN1: X -> H1
    ln_unit #(.IN_SHIFT(`SH_LN_IN), .OUT_SHIFT(`SH_LN_OUT), .META_W(MW),
              .G_FILE({MEM_DIR, "/ln1_g.mem"}), .B_FILE({MEM_DIR, "/ln1_b.mem"})) u_ln1 (
        .clk(clk), .rst(rst),
        .in_valid(x_cv[0]), .in_rows(x_cr[6:0]), .in_meta(x_cm[MW-1:0]),
        .rd_en(x_re[0]), .rd_row(x_rr[5:0]), .rd_data(x_rdat[`ROW_W-1:0]), .in_release(x_rel[0]),
        .out_ready(h1_pr), .out_ptr(h1_pp), .out_alloc(h1_al), .out_meta(h1_pm),
        .wr_en(h1_we), .wr_bank(h1_wb), .wr_row(h1_wr), .wr_lane(h1_wl), .wr_data(h1_wd),
        .row_done(h1_rdone), .row_done_bank(h1_rdb));

    // ================================================================ QKV and attention
    logic              s_free, s_start, s_done, s_wen;
    logic [MW+4:0]     s_meta;
    logic [5:0]        s_row;
    logic [3:0]        s_col;
    logic [QC-1:0]     s_lanes;
    logic [QC*8-1:0]   s_q, s_k, s_v;

    qkv_unit #(.QC(QC), .META_W(MW),
               .WQ_FILE({MEM_DIR, "/wq.mem"}), .BQ_FILE({MEM_DIR, "/bq.mem"}),
               .WK_FILE({MEM_DIR, "/wk.mem"}), .BK_FILE({MEM_DIR, "/bk.mem"}),
               .WV_FILE({MEM_DIR, "/wv.mem"}), .BV_FILE({MEM_DIR, "/bv.mem"})) u_qkv (
        .clk(clk), .rst(rst),
        .in_valid(h1_cv), .in_rows(h1_cr), .in_meta(h1_cm),
        .rd_en(h1_re), .rd_row(h1_rr), .rd_data(h1_rdat), .in_release(h1_rel),
        .slot_free(s_free), .slot_start(s_start), .slot_meta(s_meta), .slot_done(s_done),
        .w_en(s_wen), .w_row(s_row), .w_col(s_col), .w_lanes(s_lanes), .w_q(s_q), .w_k(s_k), .w_v(s_v));

    att_unit #(.KEYS(KEYS), .PVC(PVC), .QC(QC), .META_W(MW)) u_att (
        .clk(clk), .rst(rst),
        .slot_free(s_free), .slot_start(s_start), .slot_meta(s_meta), .slot_done(s_done),
        .w_en(s_wen), .w_row(s_row), .w_col(s_col), .w_lanes(s_lanes), .w_q(s_q), .w_k(s_k), .w_v(s_v),
        .c_ready(c_pr), .c_ptr(c_pp), .c_alloc(c_al), .c_meta(c_pm),
        .c_we(c_we), .c_bank(c_wb), .c_row(c_wr), .c_lane(c_wl), .c_data(c_wd),
        .c_row_done(c_rdone), .c_row_done_bank(c_rdb), .c_set_full(c_sf), .c_set_full_bank(c_sfb));

    // ================================================================ RES1: X + C -> R1
    // Row t is read when both X and C have it; one cycle later R1[t] = sat8(x + ctx), with
    // the context columns of pruned heads taken as 0.
    logic       rs_run, rs_bank;
    logic [6:0] rs_t;
    logic       rs_issue, rs_v, rs_last;
    logic [5:0] rs_row;
    logic [MW-1:0] rs_meta;

    assign rs_meta  = x_cm[2*MW-1 -: MW];
    assign r1_al    = !rs_run && x_cv[1] && c_cv && (c_cr != 7'd0) && r1_pr;
    assign r1_pm    = rs_meta;
    assign rs_issue = rs_run && (rs_t < 7'(`T)) && (rs_t < x_cr[13:7]) && (rs_t < c_cr);
    assign x_re[1]  = rs_issue;
    assign x_rr[11:6] = rs_t[5:0];
    assign c_re     = rs_issue;
    assign c_rr     = rs_t[5:0];

    always_ff @(posedge clk) begin
        if (rst) begin
            rs_run <= 1'b0;
            rs_v   <= 1'b0;
        end else begin
            if (r1_al) begin
                rs_run  <= 1'b1;
                rs_bank <= r1_pp;
                rs_t    <= '0;
            end else if (rs_v && rs_last) begin
                rs_run <= 1'b0;
            end
            if (rs_issue)
                rs_t <= rs_t + 7'd1;
            rs_v <= rs_issue;
        end
        rs_row  <= rs_t[5:0];
        rs_last <= (rs_t == 7'(`T - 1));
    end

    always_comb begin
        r1_we    = rs_v;
        r1_wb    = rs_bank;
        r1_wr    = rs_row;
        r1_wl    = '1;
        r1_rdone = rs_v;
        r1_rdb   = rs_bank;
        for (int i = 0; i < `D; i++) begin
            logic signed [7:0] c;
            c = rs_meta[i / `HEAD_DIM] ? $signed(c_rdat[i*8 +: 8]) : 8'sd0;
            r1_wd[i*8 +: 8] = sat8(64'($signed(x_rdat[`ROW_W + i*8 +: 8])) + 64'(c));
        end
    end
    assign x_rel[1] = rs_v && rs_last;
    assign c_rel    = rs_v && rs_last;

    // ================================================================ LN2: R1 -> H2
    ln_unit #(.IN_SHIFT(`SH_LN_IN), .OUT_SHIFT(`SH_LN_OUT), .META_W(MW),
              .G_FILE({MEM_DIR, "/ln2_g.mem"}), .B_FILE({MEM_DIR, "/ln2_b.mem"})) u_ln2 (
        .clk(clk), .rst(rst),
        .in_valid(r1_cv[0]), .in_rows(r1_cr[6:0]), .in_meta(r1_cm[MW-1:0]),
        .rd_en(r1_re[0]), .rd_row(r1_rr[5:0]), .rd_data(r1_rdat[`ROW_W-1:0]), .in_release(r1_rel[0]),
        .out_ready(h2_pr), .out_ptr(h2_pp), .out_alloc(h2_al), .out_meta(h2_pm),
        .wr_en(h2_we), .wr_bank(h2_wb), .wr_row(h2_wr), .wr_lane(h2_wl), .wr_data(h2_wd),
        .row_done(h2_rdone), .row_done_bank(h2_rdb));

    // ================================================================ FC1 + GELU: H2 -> G
    logic                         f1_run, f1_bank, f1_busy, f1_done;
    logic                         f1_v, f1_rl, f1_last;
    logic [5:0]                   f1_row;
    logic [7:0]                   f1_col;
    logic [F1C-1:0]               f1_lanes;
    logic signed [F1C*`ACC_W-1:0] f1_acc;

    assign g_al = !f1_run && h2_cv && g_pr;
    assign g_pm = h2_cm;

    linear_engine #(.IN_DIM(`D), .COLS(F1C), .OUT_COLS(`DFF), .W_DEPTH(`DFF),
                    .W_FILE({MEM_DIR, "/fc1_w.mem"}), .B_FILE({MEM_DIR, "/fc1_b.mem"})) u_fc1 (
        .clk(clk), .rst(rst), .start(g_al), .n_rows(6'(`T)), .col_base(8'd0), .avail(h2_cr),
        .busy(f1_busy), .done(f1_done),
        .rd_en(h2_re), .rd_addr(h2_rr), .rd_data(h2_rdat),
        .out_valid(f1_v), .out_row(f1_row), .out_col(f1_col), .out_lanes(f1_lanes),
        .out_row_last(f1_rl), .out_last(f1_last), .out_acc(f1_acc));

    always_ff @(posedge clk) begin
        if (rst)
            f1_run <= 1'b0;
        else if (g_al) begin
            f1_run  <= 1'b1;
            f1_bank <= g_pp;
        end else if (f1_done)
            f1_run <= 1'b0;
    end

    always_comb begin
        g_we    = f1_v;
        g_wb    = f1_bank;
        g_wr    = f1_row;
        g_rdone = f1_v && f1_rl;
        g_rdb   = f1_bank;
        g_wl    = '0;
        g_wd    = '0;
        for (int k = 0; k < F1C; k++)
            if (f1_lanes[k]) begin
                logic signed [7:0] f;
                f = sat8(round_shift($signed(f1_acc[k*`ACC_W +: `ACC_W]), `SH_FC1));
                g_wl[int'(f1_col) + k]          = 1'b1;
                g_wd[(int'(f1_col) + k)*8 +: 8] = gelu_lut_lookup(f);
            end
    end
    assign h2_rel = f1_done;

    // ================================================================ FC2 + residual: G, R1 -> Y
    logic                         f2_run, f2_bank, f2_busy, f2_done;
    logic                         f2_v, f2_rl, f2_last;
    logic [5:0]                   f2_row;
    logic [7:0]                   f2_col;
    logic [F2C-1:0]               f2_lanes;
    logic signed [F2C*`ACC_W-1:0] f2_acc;

    assign y_al = !f2_run && g_cv && r1_cv[1] && y_pr;
    assign y_pm = g_cm;

    linear_engine #(.IN_DIM(`DFF), .COLS(F2C), .OUT_COLS(`D), .W_DEPTH(`D),
                    .W_FILE({MEM_DIR, "/fc2_w.mem"}), .B_FILE({MEM_DIR, "/fc2_b.mem"})) u_fc2 (
        .clk(clk), .rst(rst), .start(y_al), .n_rows(6'(`T)), .col_base(8'd0), .avail(g_cr),
        .busy(f2_busy), .done(f2_done),
        .rd_en(g_re), .rd_addr(g_rr), .rd_data(g_rdat),
        .out_valid(f2_v), .out_row(f2_row), .out_col(f2_col), .out_lanes(f2_lanes),
        .out_row_last(f2_rl), .out_last(f2_last), .out_acc(f2_acc));

    // FC2 result registered while R1[row] is read; next cycle add the residual and write Y.
    logic               p2_v, p2_rl, p2_last;
    logic [5:0]         p2_row;
    logic [5:0]         p2_col;
    logic [F2C-1:0]     p2_lanes;
    logic [F2C*8-1:0]   p2_f2;
    assign r1_re[1]     = f2_v;
    assign r1_rr[11:6]  = f2_row;

    always_ff @(posedge clk) begin
        p2_row   <= f2_row;
        p2_col   <= f2_col[5:0];
        p2_lanes <= f2_lanes;
        p2_rl    <= f2_rl;
        p2_last  <= f2_last;
        for (int k = 0; k < F2C; k++)
            p2_f2[k*8 +: 8] <= sat8(round_shift($signed(f2_acc[k*`ACC_W +: `ACC_W]), `SH_FC2));
        if (rst) begin
            p2_v   <= 1'b0;
            f2_run <= 1'b0;
        end else begin
            p2_v <= f2_v;
            if (y_al) begin
                f2_run  <= 1'b1;
                f2_bank <= y_pp;
            end else if (p2_v && p2_last) begin
                f2_run <= 1'b0;
            end
        end
    end

    always_comb begin
        y_we    = p2_v;
        y_wb    = f2_bank;
        y_wr    = p2_row;
        y_rdone = p2_v && p2_rl;
        y_rdb   = f2_bank;
        y_wl    = '0;
        y_wd    = '0;
        for (int k = 0; k < F2C; k++)
            if (p2_lanes[k]) begin
                int j;
                j = int'(p2_col) + k;
                y_wl[j]        = 1'b1;
                y_wd[j*8 +: 8] = sat8(64'($signed(r1_rdat[`ROW_W + j*8 +: 8])) + 64'($signed(p2_f2[k*8 +: 8])));
            end
    end
    assign g_rel    = p2_v && p2_last;
    assign r1_rel[1] = p2_v && p2_last;

    // ================================================================ OUT: Y -> rows out
    logic       o_run, o_pend, o_valid_r;
    logic [6:0] o_t;

    assign y_re      = o_run && !o_pend && !o_valid_r && (o_t < 7'(`T)) && (o_t < y_cr);
    assign y_rr      = o_t[5:0];
    assign out_valid = o_valid_r;
    assign out_id    = y_cm[MW-1 -: 16];
    assign y_rel     = o_valid_r && out_ready && (o_t == 7'(`T - 1));

    always_ff @(posedge clk) begin
        if (rst) begin
            o_run     <= 1'b0;
            o_pend    <= 1'b0;
            o_valid_r <= 1'b0;
            o_t       <= '0;
        end else begin
            if (!o_run) begin
                if (y_cv) begin
                    o_run <= 1'b1;
                    o_t   <= '0;
                end
            end else begin
                if (y_re)
                    o_pend <= 1'b1;
                if (o_pend) begin
                    o_pend    <= 1'b0;
                    o_valid_r <= 1'b1;
                end
                if (o_valid_r && out_ready) begin
                    o_valid_r <= 1'b0;
                    o_t       <= o_t + 7'd1;
                    if (o_t == 7'(`T - 1))
                        o_run <= 1'b0;
                end
            end
        end
        if (o_pend)
            out_data <= y_rdat;
    end

endmodule
