`include "int8_params.vh"
`include "stream_params.vh"

// One pre-norm encoder block, one image at a time:
//   x   = x + Attention(LayerNorm1(x))
//   out = x + FC2(GELU(FC1(LayerNorm2(x))))
// The block receives the 50 token rows of an image on a valid/ready stream, computes it in
// phases, and sends the 50 output rows on the next stream. Phases and their units:
//   IN    receive 50 rows into buffer X                                     50 cycles
//   LN1   ln_engine: X -> H                                                 2 passes
//   HEAD  head_engine once per kept head (head mask); pruned heads skipped  per head
//   RES1  X = sat8(X + ctx), context columns of pruned heads count as 0     50 cycles
//   LN2   ln_engine: X -> H
//   FC1   linear_engine, 2 columns per cycle, GELU table: H -> G           50 * 64 cycles
//   FC2   linear_engine, 1 column per cycle, + residual: G, X -> H         50 * 64 cycles
//   OUT   send the 50 rows of H                                            3 cycles per row
// Buffers (block RAM): X, H (50 x 64 INT8), C (context, 50 x 64), G (50 x 128).
// There is no output projection after attention: the head outputs are added directly.
// MEM_DIR: folder with this block's ROM files (python/export_rtl_data.py).
module encoder_block #(
    parameter MEM_DIR = "./mem/block1"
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

    // ------------------------------------------------------------ buffers
    logic              x_rd_en, x_wr_en, h_rd_en, h_wr_en, c_rd_en, c_wr_en, g_rd_en, g_wr_en;
    logic [5:0]        x_rd_addr, x_wr_addr, h_rd_addr, h_wr_addr, c_rd_addr, c_wr_addr, g_rd_addr, g_wr_addr;
    logic [`ROW_W-1:0] x_rd_data, x_wr_data, h_rd_data, h_wr_data, c_rd_data, c_wr_data;
    logic [`GROW_W-1:0] g_rd_data, g_wr_data;
    logic [`D-1:0]     x_wr_lane, h_wr_lane, c_wr_lane;
    logic [`DFF-1:0]   g_wr_lane;

    row_ram #(.W(`ROW_W),  .DEPTH(`T)) u_xbuf (.clk(clk), .rd_en(x_rd_en), .rd_addr(x_rd_addr), .rd_data(x_rd_data),
        .wr_en(x_wr_en), .wr_addr(x_wr_addr), .wr_lane(x_wr_lane), .wr_data(x_wr_data));
    row_ram #(.W(`ROW_W),  .DEPTH(`T)) u_hbuf (.clk(clk), .rd_en(h_rd_en), .rd_addr(h_rd_addr), .rd_data(h_rd_data),
        .wr_en(h_wr_en), .wr_addr(h_wr_addr), .wr_lane(h_wr_lane), .wr_data(h_wr_data));
    row_ram #(.W(`ROW_W),  .DEPTH(`T)) u_cbuf (.clk(clk), .rd_en(c_rd_en), .rd_addr(c_rd_addr), .rd_data(c_rd_data),
        .wr_en(c_wr_en), .wr_addr(c_wr_addr), .wr_lane(c_wr_lane), .wr_data(c_wr_data));
    row_ram #(.W(`GROW_W), .DEPTH(`T)) u_gbuf (.clk(clk), .rd_en(g_rd_en), .rd_addr(g_rd_addr), .rd_data(g_rd_data),
        .wr_en(g_wr_en), .wr_addr(g_wr_addr), .wr_lane(g_wr_lane), .wr_data(g_wr_data));

    // ------------------------------------------------------------ control
    typedef enum logic [2:0] {B_IN, B_LN1, B_HEAD, B_RES1, B_LN2, B_FC1, B_FC2, B_OUT} bstate_t;
    bstate_t st;

    logic [5:0]        cnt;            // row counter of IN, RES1 and OUT
    logic [15:0]       id_r;
    logic [`HEADS-1:0] mask_r;
    logic [1:0]        head_cur;
    logic              ln1_start, ln2_start, head_start, fc1_start, fc2_start;
    logic              ln1_done, ln2_done, head_done, fc1_done, fc2_done, res1_done;
    logic              res1_iss;

    // First kept head with index >= from; found = 0 if there is none.
    function automatic logic [2:0] next_head(input logic [`HEADS-1:0] m, input int from);
        next_head = 3'b000;
        for (int h = `HEADS - 1; h >= 0; h--)
            if (h >= from && m[h])
                next_head = {1'b1, 2'(h)};
    endfunction

    logic [2:0] nh_first, nh_next;
    assign nh_first = next_head(mask_r, 0);
    assign nh_next  = next_head(mask_r, int'(head_cur) + 1);

    // OUT phase
    logic o_pend;
    logic o_valid_r;

    assign in_ready  = (st == B_IN);
    assign out_valid = o_valid_r;
    assign out_id    = id_r;

    always_ff @(posedge clk) begin
        if (rst) begin
            st         <= B_IN;
            cnt        <= '0;
            ln1_start  <= 1'b0;
            ln2_start  <= 1'b0;
            head_start <= 1'b0;
            fc1_start  <= 1'b0;
            fc2_start  <= 1'b0;
            res1_iss   <= 1'b0;
            o_pend     <= 1'b0;
            o_valid_r  <= 1'b0;
        end else begin
            ln1_start  <= 1'b0;
            ln2_start  <= 1'b0;
            head_start <= 1'b0;
            fc1_start  <= 1'b0;
            fc2_start  <= 1'b0;
            case (st)
                B_IN: if (in_valid) begin
                    if (cnt == 6'd0) begin
                        id_r   <= in_id;
                        mask_r <= head_mask;
                    end
                    if (cnt == 6'(`T - 1)) begin
                        cnt       <= '0;
                        st        <= B_LN1;
                        ln1_start <= 1'b1;
                    end else begin
                        cnt <= cnt + 6'd1;
                    end
                end
                B_LN1: if (ln1_done) begin
                    if (nh_first[2]) begin
                        st         <= B_HEAD;
                        head_cur   <= nh_first[1:0];
                        head_start <= 1'b1;
                    end else begin
                        st       <= B_RES1;
                        res1_iss <= 1'b1;
                    end
                end
                B_HEAD: if (head_done) begin
                    if (head_cur != 2'(`HEADS - 1) && nh_next[2]) begin
                        head_cur   <= nh_next[1:0];
                        head_start <= 1'b1;
                    end else begin
                        st       <= B_RES1;
                        res1_iss <= 1'b1;
                    end
                end
                B_RES1: begin
                    if (res1_iss) begin
                        if (cnt == 6'(`T - 1)) begin
                            cnt      <= '0;
                            res1_iss <= 1'b0;
                        end else begin
                            cnt <= cnt + 6'd1;
                        end
                    end
                    if (res1_done) begin
                        st        <= B_LN2;
                        ln2_start <= 1'b1;
                    end
                end
                B_LN2: if (ln2_done) begin
                    st        <= B_FC1;
                    fc1_start <= 1'b1;
                end
                B_FC1: if (fc1_done) begin
                    st        <= B_FC2;
                    fc2_start <= 1'b1;
                end
                B_FC2: if (fc2_done) begin
                    st  <= B_OUT;
                    cnt <= '0;
                end
                B_OUT: begin
                    // read row cnt, present it, wait until it is taken
                    if (!o_pend && !o_valid_r) begin
                        o_pend <= 1'b1;
                    end else if (o_pend) begin
                        o_pend    <= 1'b0;
                        o_valid_r <= 1'b1;
                    end else if (o_valid_r && out_ready) begin
                        o_valid_r <= 1'b0;
                        if (cnt == 6'(`T - 1)) begin
                            cnt <= '0;
                            st  <= B_IN;
                        end else begin
                            cnt <= cnt + 6'd1;
                        end
                    end
                end
                default: st <= B_IN;
            endcase
        end
    end

    always_ff @(posedge clk)
        if (o_pend)
            out_data <= h_rd_data;

    // ------------------------------------------------------------ LN1 / LN2
    logic       l1_rd_en, l1_wr_en, l2_rd_en, l2_wr_en, l1_busy, l2_busy;
    logic [5:0] l1_rd_addr, l1_wr_addr, l2_rd_addr, l2_wr_addr;
    logic [`D-1:0]     l1_wr_lane, l2_wr_lane;
    logic [`ROW_W-1:0] l1_wr_data, l2_wr_data;

    ln_engine #(.G_FILE({MEM_DIR, "/ln1_g.mem"}), .B_FILE({MEM_DIR, "/ln1_b.mem"})) u_ln1 (
        .clk(clk), .rst(rst), .start(ln1_start), .n_tok(6'(`T)), .busy(l1_busy), .done(ln1_done),
        .rd_en(l1_rd_en), .rd_addr(l1_rd_addr), .rd_data(x_rd_data),
        .wr_en(l1_wr_en), .wr_addr(l1_wr_addr), .wr_lane(l1_wr_lane), .wr_data(l1_wr_data));
    ln_engine #(.G_FILE({MEM_DIR, "/ln2_g.mem"}), .B_FILE({MEM_DIR, "/ln2_b.mem"})) u_ln2 (
        .clk(clk), .rst(rst), .start(ln2_start), .n_tok(6'(`T)), .busy(l2_busy), .done(ln2_done),
        .rd_en(l2_rd_en), .rd_addr(l2_rd_addr), .rd_data(x_rd_data),
        .wr_en(l2_wr_en), .wr_addr(l2_wr_addr), .wr_lane(l2_wr_lane), .wr_data(l2_wr_data));

    // ------------------------------------------------------------ attention heads
    logic       he_rd_en, he_busy, cw_en;
    logic [5:0] he_rd_addr, cw_row, cw_lane;
    logic [7:0] cw_data;

    head_engine #(
        .WQ_FILE({MEM_DIR, "/wq.mem"}), .BQ_FILE({MEM_DIR, "/bq.mem"}),
        .WK_FILE({MEM_DIR, "/wk.mem"}), .BK_FILE({MEM_DIR, "/bk.mem"}),
        .WV_FILE({MEM_DIR, "/wv.mem"}), .BV_FILE({MEM_DIR, "/bv.mem"})
    ) u_head (
        .clk(clk), .rst(rst), .start(head_start), .head(head_cur), .busy(he_busy), .done(head_done),
        .rd_en(he_rd_en), .rd_addr(he_rd_addr), .rd_data(h_rd_data),
        .cw_en(cw_en), .cw_row(cw_row), .cw_lane(cw_lane), .cw_data(cw_data));

    // ------------------------------------------------------------ RES1
    // issue row cnt (read X and C); one cycle later write X = sat8(X + ctx)
    logic       r1_valid, r1_last;
    logic [5:0] r1_t;
    always_ff @(posedge clk) begin
        r1_t     <= cnt;
        r1_last  <= (cnt == 6'(`T - 1));
        r1_valid <= rst ? 1'b0 : (st == B_RES1 && res1_iss);
    end
    logic [`ROW_W-1:0] r1_row;
    always_comb begin
        for (int i = 0; i < `D; i++) begin
            logic signed [7:0] c;
            c = mask_r[i / `HEAD_DIM] ? $signed(c_rd_data[i*8 +: 8]) : 8'sd0;
            r1_row[i*8 +: 8] = sat8(64'($signed(x_rd_data[i*8 +: 8])) + 64'(c));
        end
    end
    logic res1_done_r;
    always_ff @(posedge clk)
        res1_done_r <= rst ? 1'b0 : (r1_valid && r1_last);
    assign res1_done = res1_done_r;

    // ------------------------------------------------------------ FC1 + GELU
    logic                        f1_rd_en, f1_busy, f1_valid, f1_last;
    logic [5:0]                  f1_rd_addr, f1_row;
    logic [7:0]                  f1_col;
    logic signed [`FC1_COLS*`ACC_W-1:0] f1_acc;

    linear_engine #(.IN_DIM(`D), .COLS(`FC1_COLS), .OUT_COLS(`DFF), .W_DEPTH(`DFF / `FC1_COLS),
                    .W_FILE({MEM_DIR, "/fc1_w.mem"}), .B_FILE({MEM_DIR, "/fc1_b.mem"})) u_fc1 (
        .clk(clk), .rst(rst), .start(fc1_start), .n_rows(6'(`T)), .col_base(8'd0),
        .busy(f1_busy), .done(fc1_done),
        .rd_en(f1_rd_en), .rd_addr(f1_rd_addr), .rd_data(h_rd_data),
        .out_valid(f1_valid), .out_row(f1_row), .out_col(f1_col), .out_last(f1_last), .out_acc(f1_acc));

    // ------------------------------------------------------------ FC2 + residual 2
    logic                     f2_rd_en, f2_busy, f2_valid, f2_last;
    logic [5:0]               f2_rd_addr, f2_row;
    logic [7:0]               f2_col;
    logic signed [`ACC_W-1:0] f2_acc;

    linear_engine #(.IN_DIM(`DFF), .COLS(1), .OUT_COLS(`D), .W_DEPTH(`D),
                    .W_FILE({MEM_DIR, "/fc2_w.mem"}), .B_FILE({MEM_DIR, "/fc2_b.mem"})) u_fc2 (
        .clk(clk), .rst(rst), .start(fc2_start), .n_rows(6'(`T)), .col_base(8'd0),
        .busy(f2_busy), .done(),
        .rd_en(f2_rd_en), .rd_addr(f2_rd_addr), .rd_data(g_rd_data),
        .out_valid(f2_valid), .out_row(f2_row), .out_col(f2_col), .out_last(f2_last), .out_acc(f2_acc));

    // f2 result registered while X[row] (residual 1) is read; next cycle add and write H.
    logic              p2_valid, p2_last;
    logic [5:0]        p2_row;
    logic [5:0]        p2_col;
    logic signed [7:0] p2_f2;
    always_ff @(posedge clk) begin
        p2_row   <= f2_row;
        p2_col   <= f2_col[5:0];
        p2_last  <= f2_last;
        p2_f2    <= sat8(round_shift(f2_acc, `SH_FC2));
        p2_valid <= rst ? 1'b0 : f2_valid;
    end
    logic fc2_done_r;
    always_ff @(posedge clk)
        fc2_done_r <= rst ? 1'b0 : (p2_valid && p2_last);
    assign fc2_done = fc2_done_r;

    // ------------------------------------------------------------ buffer port multiplexing
    always_comb begin
        // X read: LN1, LN2, RES1, FC2 residual
        x_rd_en   = 1'b0;
        x_rd_addr = '0;
        case (st)
            B_LN1:  begin x_rd_en = l1_rd_en; x_rd_addr = l1_rd_addr; end
            B_LN2:  begin x_rd_en = l2_rd_en; x_rd_addr = l2_rd_addr; end
            B_RES1: begin x_rd_en = res1_iss; x_rd_addr = cnt; end
            B_FC2:  begin x_rd_en = f2_valid; x_rd_addr = f2_row; end
            default: ;
        endcase
        // X write: IN, RES1
        x_wr_en   = 1'b0;
        x_wr_addr = '0;
        x_wr_lane = '1;
        x_wr_data = in_data;
        if (st == B_IN) begin
            x_wr_en   = in_valid;
            x_wr_addr = cnt;
        end else if (st == B_RES1) begin
            x_wr_en   = r1_valid;
            x_wr_addr = r1_t;
            x_wr_data = r1_row;
        end
        // C read: RES1; C write: attention heads
        c_rd_en   = (st == B_RES1) && res1_iss;
        c_rd_addr = cnt;
        c_wr_en   = cw_en;
        c_wr_addr = cw_row;
        c_wr_lane = `D'(1) << cw_lane;
        c_wr_data = {`D{cw_data}};
        // H read: attention heads (Q/K/V input), FC1, OUT
        h_rd_en   = 1'b0;
        h_rd_addr = '0;
        case (st)
            B_HEAD: begin h_rd_en = he_rd_en; h_rd_addr = he_rd_addr; end
            B_FC1:  begin h_rd_en = f1_rd_en; h_rd_addr = f1_rd_addr; end
            B_OUT:  begin h_rd_en = !o_pend && !o_valid_r; h_rd_addr = cnt; end
            default: ;
        endcase
        // H write: LN1, LN2, FC2 + residual
        h_wr_en   = 1'b0;
        h_wr_addr = '0;
        h_wr_lane = '0;
        h_wr_data = '0;
        case (st)
            B_LN1: begin h_wr_en = l1_wr_en; h_wr_addr = l1_wr_addr; h_wr_lane = l1_wr_lane; h_wr_data = l1_wr_data; end
            B_LN2: begin h_wr_en = l2_wr_en; h_wr_addr = l2_wr_addr; h_wr_lane = l2_wr_lane; h_wr_data = l2_wr_data; end
            B_FC2: begin
                h_wr_en   = p2_valid;
                h_wr_addr = p2_row;
                h_wr_lane = `D'(1) << p2_col;
                h_wr_data = {`D{sat8(64'($signed(x_rd_data[p2_col*8 +: 8])) + 64'(p2_f2))}};
            end
            default: ;
        endcase
        // G read: FC2; G write: FC1 + GELU
        g_rd_en   = f2_rd_en;
        g_rd_addr = f2_rd_addr;
        g_wr_en   = f1_valid;
        g_wr_addr = f1_row;
        g_wr_lane = '0;
        g_wr_data = '0;
        for (int k = 0; k < `FC1_COLS; k++) begin
            logic signed [7:0] f1;
            f1 = sat8(round_shift($signed(f1_acc[k*`ACC_W +: `ACC_W]), `SH_FC1));
            g_wr_lane[int'(f1_col) + k]          = 1'b1;
            g_wr_data[(int'(f1_col) + k)*8 +: 8] = gelu_lut_lookup(f1);
        end
    end

endmodule
