`include "int8_params.vh"

// Patch embedding in hardware. Receives a raw image as 28 rows of 28 pixels (0 .. 255) and
// sends the 50 INT8 token rows of block 1's input:
//   token 0      = sat8(round_shift(pos[0], SH_POS_CLS))           (CLS token + position 0)
//   token p + 1  = sat8(round_shift(q_p . W' + b' + (pos[p+1] << SH_POS_ACC), SH_PE))
// where q_p are the 16 pixels of patch p (raster order, 4 x 4) as q = pixel - 128, and W', b'
// already contain the input normalization (python/vit_int8.py, quantize_patch_embedding).
// The convolution is a linear_engine with PEC 16-term columns per cycle: 49 * ceil(64/PEC)
// cycles per image. Phases: IN (28 rows), CLS row, CALC (49 patches), OUT (50 rows).
// The frontend is much faster than an encoder block, so its phases simply follow each other.
// MEM_DIR: pe_w.mem (64 words of 16 weights), pe_b.mem (64 biases), pos.mem (50 rows of 64).
module frontend #(
    parameter     MEM_DIR = "./mem/patch_embed",
    parameter int PEC     = 2
) (
    input  logic                  clk,
    input  logic                  rst,

    input  logic                  px_valid,
    output logic                  px_ready,
    input  logic [15:0]           px_id,
    input  logic [`IMG_ROW_W-1:0] px_data,

    output logic                  out_valid,
    input  logic                  out_ready,
    output logic [15:0]           out_id,
    output logic [`ROW_W-1:0]     out_data
);

    `include "int8_math.vh"

    localparam int PW = `PATCH_PIX * 8;     // 128: one patch

    // ------------------------------------------------------------ storage
    logic [`IMG_ROW_W-1:0] img [0:`IMG-1];  // the current image

    logic [`ROW_W-1:0] pos [0:`T-1];        // position table (ROM)
    initial $readmemh({MEM_DIR, "/pos.mem"}, pos);

    logic              t_rd_en, t_wr_en;
    logic [5:0]        t_rd_addr, t_wr_addr;
    logic [`ROW_W-1:0] t_rd_data, t_wr_data;
    logic [`D-1:0]     t_wr_lane;
    row_ram #(.W(`ROW_W), .DEPTH(`T)) u_tokbuf (.clk(clk), .rd_en(t_rd_en), .rd_addr(t_rd_addr), .rd_data(t_rd_data),
        .wr_en(t_wr_en), .wr_addr(t_wr_addr), .wr_lane(t_wr_lane), .wr_data(t_wr_data));

    // ------------------------------------------------------------ control
    typedef enum logic [2:0] {F_IN, F_CLS0, F_CLS1, F_CALC, F_OUT} fstate_t;
    fstate_t st;

    logic [5:0]  cnt;
    logic [15:0] id_r;
    logic        pe_start, pe_done;
    logic        o_pend, o_valid_r;
    logic [`ROW_W-1:0] pos_row;

    assign px_ready  = (st == F_IN);
    assign out_valid = o_valid_r;
    assign out_id    = id_r;

    always_ff @(posedge clk) begin
        if (rst) begin
            st        <= F_IN;
            cnt       <= '0;
            pe_start  <= 1'b0;
            o_pend    <= 1'b0;
            o_valid_r <= 1'b0;
        end else begin
            pe_start <= 1'b0;
            case (st)
                F_IN: if (px_valid) begin
                    img[cnt] <= px_data;
                    if (cnt == 6'd0)
                        id_r <= px_id;
                    if (cnt == 6'(`IMG - 1)) begin
                        cnt <= '0;
                        st  <= F_CLS0;
                    end else begin
                        cnt <= cnt + 6'd1;
                    end
                end
                F_CLS0: st <= F_CLS1;                 // position row 0 is read
                F_CLS1: begin                         // CLS token written, start the patches
                    st       <= F_CALC;
                    pe_start <= 1'b1;
                end
                F_CALC: if (pe_done) begin
                    st  <= F_OUT;
                    cnt <= '0;
                end
                F_OUT: begin
                    if (!o_pend && !o_valid_r) begin
                        o_pend <= 1'b1;
                    end else if (o_pend) begin
                        o_pend    <= 1'b0;
                        o_valid_r <= 1'b1;
                    end else if (o_valid_r && out_ready) begin
                        o_valid_r <= 1'b0;
                        if (cnt == 6'(`T - 1)) begin
                            cnt <= '0;
                            st  <= F_IN;
                        end else begin
                            cnt <= cnt + 6'd1;
                        end
                    end
                end
                default: st <= F_IN;
            endcase
        end
    end

    always_ff @(posedge clk)
        if (o_pend)
            out_data <= t_rd_data;

    // ------------------------------------------------------------ patches -> linear_engine
    // Read port of the "patch buffer": the 16 pixels of patch rd_addr, as q = pixel - 128
    // (inverting the top bit), registered like a RAM read.
    logic          pe_rd_en;
    logic [5:0]    pe_rd_addr;
    logic [PW-1:0] patch_q;
    always_ff @(posedge clk) begin
        if (pe_rd_en) begin
            int pr, pc;
            pr = int'(pe_rd_addr) / `GRID;
            pc = int'(pe_rd_addr) % `GRID;
            for (int i = 0; i < `PATCH; i++)
                for (int j = 0; j < `PATCH; j++) begin
                    logic [7:0] p;
                    p = img[pr*`PATCH + i][(pc*`PATCH + j)*8 +: 8];
                    patch_q[(i*`PATCH + j)*8 +: 8] <= {~p[7], p[6:0]};
                end
        end
    end

    logic                         pe_valid, pe_last, pe_rl, pe_busy, pe_edone;
    logic [5:0]                   pe_row;
    logic [7:0]                   pe_col;
    logic [PEC-1:0]               pe_lanes;
    logic signed [PEC*`ACC_W-1:0] pe_acc;

    linear_engine #(.IN_DIM(`PATCH_PIX), .COLS(PEC), .OUT_COLS(`D), .W_DEPTH(`D),
                    .W_FILE({MEM_DIR, "/pe_w.mem"}), .B_FILE({MEM_DIR, "/pe_b.mem"})) u_pe (
        .clk(clk), .rst(rst), .start(pe_start), .n_rows(6'(`PATCHES)), .col_base(8'd0), .avail(7'(`PATCHES)),
        .busy(pe_busy), .done(pe_edone),
        .rd_en(pe_rd_en), .rd_addr(pe_rd_addr), .rd_data(patch_q),
        .out_valid(pe_valid), .out_row(pe_row), .out_col(pe_col), .out_lanes(pe_lanes),
        .out_row_last(pe_rl), .out_last(pe_last), .out_acc(pe_acc));

    // Add the position values (row p + 1 of the table, read one cycle later) and round.
    logic                         q_valid, q_last;
    logic [5:0]                   q_tok, q_col;
    logic [PEC-1:0]               q_lanes;
    logic signed [PEC*`ACC_W-1:0] q_acc;
    always_ff @(posedge clk) begin
        pos_row <= pos[(st == F_CALC) ? (pe_row + 6'd1) : 6'd0];
        q_tok   <= pe_row + 6'd1;
        q_col   <= pe_col[5:0];
        q_lanes <= pe_lanes;
        q_acc   <= pe_acc;
        q_last  <= pe_last;
        q_valid <= rst ? 1'b0 : pe_valid;
    end
    logic pe_done_r;
    always_ff @(posedge clk)
        pe_done_r <= rst ? 1'b0 : (q_valid && q_last);
    assign pe_done = pe_done_r;

    // ------------------------------------------------------------ token buffer ports
    always_comb begin
        t_wr_en   = 1'b0;
        t_wr_addr = '0;
        t_wr_lane = '0;
        t_wr_data = '0;
        if (st == F_CLS1) begin
            t_wr_en   = 1'b1;
            t_wr_addr = 6'd0;
            t_wr_lane = '1;
            for (int j = 0; j < `D; j++)
                t_wr_data[j*8 +: 8] = sat8(round_shift(64'($signed(pos_row[j*8 +: 8])), `SH_POS_CLS));
        end else if (st == F_CALC) begin
            t_wr_en   = q_valid;
            t_wr_addr = q_tok;
            for (int k = 0; k < PEC; k++)
                if (q_lanes[k]) begin
                    int j;
                    j = int'(q_col) + k;
                    t_wr_lane[j]        = 1'b1;
                    t_wr_data[j*8 +: 8] = sat8(round_shift(64'($signed(q_acc[k*`ACC_W +: `ACC_W])) +
                                                           (64'($signed(pos_row[j*8 +: 8])) <<< `SH_POS_ACC), `SH_PE));
                end
        end
        t_rd_en   = (st == F_OUT) && !o_pend && !o_valid_r;
        t_rd_addr = cnt;
    end

endmodule
