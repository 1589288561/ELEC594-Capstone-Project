`include "int8_params.vh"

// Final stage after block 6. The classifier only uses the CLS token, and LayerNorm works
// on each token separately, so only token 0 is kept from the 50 incoming rows. The
// computation starts as soon as token 0 has arrived; the other 49 rows are accepted and
// dropped while it runs (a new token 0 waits until the previous result has been taken):
//   ENC   encoder LayerNorm      (ln_engine, 1 token)
//   MOD   model LayerNorm        (ln_engine, 1 token)
//   FC1   classifier fc1 + tanh  (linear_engine, 64 columns of 64 terms, one per cycle)
//   FC2   logits = sat32(tanh . W2 + b2), INT32, and the argmax (first maximum)
//   OUT   result held until res_ready
// MEM_DIR: enc_g/b.mem, mod_g/b.mem, cfc1_w/b.mem, cfc2_w/b.mem.
module final_stage #(
    parameter MEM_DIR = "./mem/final"
) (
    input  logic                    clk,
    input  logic                    rst,

    input  logic                    in_valid,
    output logic                    in_ready,
    input  logic [15:0]             in_id,
    input  logic [`ROW_W-1:0]       in_data,

    output logic                    res_valid,
    input  logic                    res_ready,
    output logic [15:0]             res_id,
    output logic [`VEC_LOGIT_W-1:0] logits_flat,
    output logic [3:0]              pred_class
);

    `include "int8_math.vh"
    `include "tanh_lut.vh"

    typedef enum logic [2:0] {S_IDLE, S_ENC, S_MOD, S_FC1, S_FC2, S_OUT} sstate_t;
    sstate_t st;

    logic [5:0]  cnt;
    logic [15:0] id_r;
    logic        enc_start, mod_start, fc1_start, fc2_start;
    logic        enc_done, mod_done, fc1_done, fc2_done;

    // One-row buffers: R0 = token 0, R1 = after ENC, R2 = after MOD, R3 = tanh output.
    logic              r0_rd_en, r1_rd_en, r2_rd_en, r3_rd_en;
    logic              r0_wr_en, r1_wr_en, r2_wr_en, r3_wr_en;
    logic [5:0]        r0_rd_addr, r1_rd_addr, r2_rd_addr, r3_rd_addr;
    logic [5:0]        r1_wr_addr, r2_wr_addr;
    logic [`ROW_W-1:0] r0_rd_data, r1_rd_data, r2_rd_data, r3_rd_data;
    logic [`ROW_W-1:0] r1_wr_data, r2_wr_data, r3_wr_data;
    logic [`D-1:0]     r1_wr_lane, r2_wr_lane, r3_wr_lane;

    row_ram #(.W(`ROW_W), .DEPTH(2)) u_r0 (.clk(clk), .rd_en(r0_rd_en), .rd_addr(r0_rd_addr[0]), .rd_data(r0_rd_data),
        .wr_en(r0_wr_en), .wr_addr(1'b0), .wr_lane('1), .wr_data(in_data));
    row_ram #(.W(`ROW_W), .DEPTH(2)) u_r1 (.clk(clk), .rd_en(r1_rd_en), .rd_addr(r1_rd_addr[0]), .rd_data(r1_rd_data),
        .wr_en(r1_wr_en), .wr_addr(r1_wr_addr[0]), .wr_lane(r1_wr_lane), .wr_data(r1_wr_data));
    row_ram #(.W(`ROW_W), .DEPTH(2)) u_r2 (.clk(clk), .rd_en(r2_rd_en), .rd_addr(r2_rd_addr[0]), .rd_data(r2_rd_data),
        .wr_en(r2_wr_en), .wr_addr(r2_wr_addr[0]), .wr_lane(r2_wr_lane), .wr_data(r2_wr_data));
    row_ram #(.W(`ROW_W), .DEPTH(2)) u_r3 (.clk(clk), .rd_en(r3_rd_en), .rd_addr(r3_rd_addr[0]), .rd_data(r3_rd_data),
        .wr_en(r3_wr_en), .wr_addr(1'b0), .wr_lane(r3_wr_lane), .wr_data(r3_wr_data));

    // rows 1 .. 49 are always taken (and dropped); row 0 only when the stage is idle
    assign in_ready  = (cnt != 6'd0) || (st == S_IDLE);
    assign r0_wr_en  = (st == S_IDLE) && in_valid && (cnt == 6'd0);
    assign res_valid = (st == S_OUT);
    assign res_id    = id_r;

    always_ff @(posedge clk) begin
        if (rst) begin
            st        <= S_IDLE;
            cnt       <= '0;
            enc_start <= 1'b0;
            mod_start <= 1'b0;
            fc1_start <= 1'b0;
            fc2_start <= 1'b0;
        end else begin
            enc_start <= 1'b0;
            mod_start <= 1'b0;
            fc1_start <= 1'b0;
            fc2_start <= 1'b0;
            if (in_valid && in_ready)
                cnt <= (cnt == 6'(`T - 1)) ? 6'd0 : cnt + 6'd1;
            case (st)
                S_IDLE: if (in_valid && cnt == 6'd0) begin
                    id_r      <= in_id;
                    st        <= S_ENC;
                    enc_start <= 1'b1;
                end
                S_ENC: if (enc_done) begin st <= S_MOD; mod_start <= 1'b1; end
                S_MOD: if (mod_done) begin st <= S_FC1; fc1_start <= 1'b1; end
                S_FC1: if (fc1_done) begin st <= S_FC2; fc2_start <= 1'b1; end
                S_FC2: if (fc2_done) st <= S_OUT;
                S_OUT: if (res_ready) st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ LayerNorms
    logic e_busy, m_busy;
    ln_engine #(.IN_SHIFT(`SH_LN_IN), .OUT_SHIFT(`SH_LN_OUT),
                .G_FILE({MEM_DIR, "/enc_g.mem"}), .B_FILE({MEM_DIR, "/enc_b.mem"})) u_enc (
        .clk(clk), .rst(rst), .start(enc_start), .n_tok(6'd1), .busy(e_busy), .done(enc_done),
        .rd_en(r0_rd_en), .rd_addr(r0_rd_addr), .rd_data(r0_rd_data),
        .wr_en(r1_wr_en), .wr_addr(r1_wr_addr), .wr_lane(r1_wr_lane), .wr_data(r1_wr_data));
    ln_engine #(.IN_SHIFT(`SH_LN2_IN), .OUT_SHIFT(`SH_LN_OUT),
                .G_FILE({MEM_DIR, "/mod_g.mem"}), .B_FILE({MEM_DIR, "/mod_b.mem"})) u_mod (
        .clk(clk), .rst(rst), .start(mod_start), .n_tok(6'd1), .busy(m_busy), .done(mod_done),
        .rd_en(r1_rd_en), .rd_addr(r1_rd_addr), .rd_data(r1_rd_data),
        .wr_en(r2_wr_en), .wr_addr(r2_wr_addr), .wr_lane(r2_wr_lane), .wr_data(r2_wr_data));

    // ------------------------------------------------------------ classifier fc1 + tanh
    logic                     c1_valid, c1_last, c1_busy, c1_rl;
    logic [0:0]               c1_lanes;
    logic [5:0]               c1_row;
    logic [7:0]               c1_col;
    logic signed [`ACC_W-1:0] c1_acc;
    linear_engine #(.IN_DIM(`D), .COLS(1), .OUT_COLS(`D), .W_DEPTH(`D),
                    .W_FILE({MEM_DIR, "/cfc1_w.mem"}), .B_FILE({MEM_DIR, "/cfc1_b.mem"})) u_cfc1 (
        .clk(clk), .rst(rst), .start(fc1_start), .n_rows(6'd1), .col_base(8'd0), .avail(7'd1),
        .busy(c1_busy), .done(fc1_done),
        .rd_en(r2_rd_en), .rd_addr(r2_rd_addr), .rd_data(r2_rd_data),
        .out_valid(c1_valid), .out_row(c1_row), .out_col(c1_col), .out_lanes(c1_lanes),
        .out_row_last(c1_rl), .out_last(c1_last), .out_acc(c1_acc));

    assign r3_wr_en   = c1_valid;
    assign r3_wr_lane = `D'(1) << c1_col[5:0];
    assign r3_wr_data = {`D{tanh_lut_lookup(sat8(round_shift(64'(c1_acc), `SH_CFC1)))}};

    // ------------------------------------------------------------ classifier fc2 + argmax
    logic                     c2_valid, c2_last, c2_busy, c2_rl;
    logic [0:0]               c2_lanes;
    logic [5:0]               c2_row;
    logic [7:0]               c2_col;
    logic signed [`ACC_W-1:0] c2_acc;
    linear_engine #(.IN_DIM(`D), .COLS(1), .OUT_COLS(`N_CLASSES), .W_DEPTH(`N_CLASSES),
                    .W_FILE({MEM_DIR, "/cfc2_w.mem"}), .B_FILE({MEM_DIR, "/cfc2_b.mem"})) u_cfc2 (
        .clk(clk), .rst(rst), .start(fc2_start), .n_rows(6'd1), .col_base(8'd0), .avail(7'd1),
        .busy(c2_busy), .done(fc2_done),
        .rd_en(r3_rd_en), .rd_addr(r3_rd_addr), .rd_data(r3_rd_data),
        .out_valid(c2_valid), .out_row(c2_row), .out_col(c2_col), .out_lanes(c2_lanes),
        .out_row_last(c2_rl), .out_last(c2_last), .out_acc(c2_acc));

    logic signed [`LOGIT_W-1:0] best;
    always_ff @(posedge clk) begin
        if (c2_valid) begin
            logic signed [`LOGIT_W-1:0] lg;
            lg = sat32(64'(c2_acc));
            logits_flat[int'(c2_col)*`LOGIT_W +: `LOGIT_W] <= lg;
            if (c2_col == 8'd0 || lg > best) begin
                best       <= lg;
                pred_class <= c2_col[3:0];
            end
        end
    end

endmodule
