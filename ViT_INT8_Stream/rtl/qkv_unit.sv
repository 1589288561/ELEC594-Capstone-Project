`include "int8_params.vh"

// Q/K/V projections, one head at a time. For each image (LayerNorm1 output, read from the
// H1 buffer) and each kept head h, the three linear units compute the 16 columns of head h
// of Q, K and V for the 50 tokens (QC columns of each matrix per cycle) and write them into
// a free head slot of att_unit; the slot is marked full when all 50 rows are written.
// Token t is read as soon as LayerNorm1 has written it (t < in_rows).
//
// Slots are used in order; while att_unit works on one head, this unit already fills the
// other slot with the next head (of the same or of the next image). An image without kept
// heads gets one empty slot (null) so that att_unit still produces its context buffer.
//
// Slot tag (SMETA_W bits): {image tag (META_W), head (2), first kept head, last kept head, null}.
module qkv_unit #(
    parameter int QC      = 1,
    parameter int META_W  = 20,
    parameter     WQ_FILE = "wq.mem",
    parameter     BQ_FILE = "bq.mem",
    parameter     WK_FILE = "wk.mem",
    parameter     BK_FILE = "bk.mem",
    parameter     WV_FILE = "wv.mem",
    parameter     BV_FILE = "bv.mem"
) (
    input  logic                       clk,
    input  logic                       rst,

    // H1 buffer (consumer port)
    input  logic                       in_valid,
    input  logic [6:0]                 in_rows,
    input  logic [META_W-1:0]          in_meta,      // {image id, head mask}
    output logic                       rd_en,
    output logic [5:0]                 rd_row,
    input  logic [`ROW_W-1:0]          rd_data,
    output logic                       in_release,

    // head slots of att_unit
    input  logic                       slot_free,
    output logic                       slot_start,
    output logic [META_W+4:0]          slot_meta,
    output logic                       slot_done,
    output logic                       w_en,
    output logic [5:0]                 w_row,
    output logic [3:0]                 w_col,        // first column (0 .. 15) of the group
    output logic [QC-1:0]              w_lanes,
    output logic [QC*8-1:0]            w_q,
    output logic [QC*8-1:0]            w_k,
    output logic [QC*8-1:0]            w_v
);

    `include "int8_math.vh"

    typedef enum logic [2:0] {Q_IDLE, Q_WAIT, Q_RUN, Q_NULL, Q_NULL2} qstate_t;
    qstate_t st;

    logic [`HEADS-1:0] mask;
    logic [1:0]        h;
    logic [2:0]        nh_first, nh_next;
    logic              eng_start, q_done, k_busy, v_busy, k_done, v_done, q_busy;

    // First kept head with index >= from ({found, index}).
    function automatic logic [2:0] next_head(input logic [`HEADS-1:0] m, input int from);
        next_head = 3'b000;
        for (int i = `HEADS - 1; i >= 0; i--)
            if (i >= from && m[i])
                next_head = {1'b1, 2'(i)};
    endfunction

    assign nh_first = next_head(in_meta[`HEADS-1:0], 0);
    assign nh_next  = next_head(mask, int'(h) + 1);

    assign eng_start  = (st == Q_WAIT) && slot_free;
    assign slot_start = eng_start || ((st == Q_NULL) && slot_free);
    // {image tag, head, first, last, null}
    assign slot_meta  = (st == Q_NULL) ? {in_meta, 2'b00, 1'b1, 1'b1, 1'b1}
                                       : {in_meta, h, (h == nh_first[1:0]), !nh_next[2], 1'b0};
    assign slot_done  = q_done || (st == Q_NULL2);
    assign in_release = (q_done && !nh_next[2]) || (st == Q_NULL2);

    always_ff @(posedge clk) begin
        if (rst) begin
            st <= Q_IDLE;
        end else begin
            case (st)
                Q_IDLE: if (in_valid) begin
                    mask <= in_meta[`HEADS-1:0];
                    if (nh_first[2]) begin
                        h  <= nh_first[1:0];
                        st <= Q_WAIT;
                    end else begin
                        st <= Q_NULL;
                    end
                end
                Q_WAIT: if (slot_free) st <= Q_RUN;
                Q_RUN:  if (q_done) begin
                    if (nh_next[2]) begin
                        h  <= nh_next[1:0];
                        st <= Q_WAIT;
                    end else begin
                        st <= Q_IDLE;
                    end
                end
                Q_NULL:  if (slot_free) st <= Q_NULL2;
                Q_NULL2: st <= Q_IDLE;
                default: st <= Q_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ three linear units in lockstep
    logic                      qo_valid, ko_valid, vo_valid, qo_rl, ko_rl, vo_rl, qo_last, ko_last, vo_last;
    logic [5:0]                qo_row, ko_row, vo_row;
    logic [7:0]                qo_col, ko_col, vo_col;
    logic [QC-1:0]             qo_lanes, ko_lanes, vo_lanes;
    logic signed [QC*`ACC_W-1:0] qo_acc, ko_acc, vo_acc;
    logic                      k_rd_en, v_rd_en;
    logic [5:0]                k_rd_row, v_rd_row;

    linear_engine #(.IN_DIM(`D), .COLS(QC), .OUT_COLS(`HEAD_DIM), .W_DEPTH(`D), .W_FILE(WQ_FILE), .B_FILE(BQ_FILE)) u_q (
        .clk(clk), .rst(rst), .start(eng_start), .n_rows(6'(`T)), .col_base({2'b00, h, 4'b0000}), .avail(in_rows),
        .busy(q_busy), .done(q_done), .rd_en(rd_en), .rd_addr(rd_row), .rd_data(rd_data),
        .out_valid(qo_valid), .out_row(qo_row), .out_col(qo_col), .out_lanes(qo_lanes),
        .out_row_last(qo_rl), .out_last(qo_last), .out_acc(qo_acc));
    linear_engine #(.IN_DIM(`D), .COLS(QC), .OUT_COLS(`HEAD_DIM), .W_DEPTH(`D), .W_FILE(WK_FILE), .B_FILE(BK_FILE)) u_k (
        .clk(clk), .rst(rst), .start(eng_start), .n_rows(6'(`T)), .col_base({2'b00, h, 4'b0000}), .avail(in_rows),
        .busy(k_busy), .done(k_done), .rd_en(k_rd_en), .rd_addr(k_rd_row), .rd_data(rd_data),
        .out_valid(ko_valid), .out_row(ko_row), .out_col(ko_col), .out_lanes(ko_lanes),
        .out_row_last(ko_rl), .out_last(ko_last), .out_acc(ko_acc));
    linear_engine #(.IN_DIM(`D), .COLS(QC), .OUT_COLS(`HEAD_DIM), .W_DEPTH(`D), .W_FILE(WV_FILE), .B_FILE(BV_FILE)) u_v (
        .clk(clk), .rst(rst), .start(eng_start), .n_rows(6'(`T)), .col_base({2'b00, h, 4'b0000}), .avail(in_rows),
        .busy(v_busy), .done(v_done), .rd_en(v_rd_en), .rd_addr(v_rd_row), .rd_data(rd_data),
        .out_valid(vo_valid), .out_row(vo_row), .out_col(vo_col), .out_lanes(vo_lanes),
        .out_row_last(vo_rl), .out_last(vo_last), .out_acc(vo_acc));

    always_comb begin
        w_en    = qo_valid;
        w_row   = qo_row;
        w_col   = qo_col[3:0];
        w_lanes = qo_lanes;
        for (int c = 0; c < QC; c++) begin
            w_q[c*8 +: 8] = sat8(round_shift($signed(qo_acc[c*`ACC_W +: `ACC_W]), `SH_QK));
            w_k[c*8 +: 8] = sat8(round_shift($signed(ko_acc[c*`ACC_W +: `ACC_W]), `SH_QK));
            w_v[c*8 +: 8] = sat8(round_shift($signed(vo_acc[c*`ACC_W +: `ACC_W]), `SH_V));
        end
    end

endmodule
