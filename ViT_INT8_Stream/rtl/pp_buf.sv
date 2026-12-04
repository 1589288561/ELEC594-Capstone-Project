// Ping-pong image buffer between two units (block RAM, NBANK banks of DEPTH rows, 2 by
// default; a buffer whose image is held for a long time, like X, gets 3).
//
// The producer allocates a bank for each new image (p_alloc, only when p_ready), writes
// its rows into that bank (any order of lanes, per-lane write enables) and reports each
// completed row with row_done (rows complete in order) or all rows at once with set_full.
// The first row may be written and completed in the same cycle as p_alloc.
// While the producer fills one bank, the consumers still read the other one, so two
// consecutive images can be in the two units at the same time.
//
// Up to NCONS consumers read the same images, each through its own read port and at its
// own pace: consumer i sees its current bank (c_valid), the number of completed rows
// (c_rows) and the image tag (c_meta); it may read row t once c_rows > t (this is what
// lets a unit start on token 0 before the producer has finished token 49). When it is
// done with the image it pulses c_release and moves to the other bank. A bank becomes
// free again when every consumer has released it.
module pp_buf #(
    parameter int W      = 512,
    parameter int DEPTH  = 50,
    parameter int LANE_W = 8,
    parameter int META_W = 20,
    parameter int NCONS  = 1,
    parameter int NBANK  = 2,
    parameter int BKW    = (NBANK > 2) ? $clog2(NBANK) : 1
) (
    input  logic                      clk,
    input  logic                      rst,

    // producer
    output logic                      p_ready,         // bank p_ptr is free
    output logic [BKW-1:0]            p_ptr,           // bank the next p_alloc gets
    input  logic                      p_alloc,
    input  logic [META_W-1:0]         p_meta,
    input  logic                      wr_en,
    input  logic [BKW-1:0]            wr_bank,
    input  logic [5:0]                wr_row,
    input  logic [W/LANE_W-1:0]       wr_lane,
    input  logic [W-1:0]              wr_data,
    input  logic                      row_done,
    input  logic [BKW-1:0]            row_done_bank,
    input  logic                      set_full,
    input  logic [BKW-1:0]            set_full_bank,

    // consumers
    output logic [NCONS-1:0]          c_valid,
    output logic [NCONS*7-1:0]        c_rows,
    output logic [NCONS*META_W-1:0]   c_meta,
    input  logic [NCONS-1:0]          rd_en,
    input  logic [NCONS*6-1:0]        rd_row,
    output logic [NCONS*W-1:0]        rd_data,
    input  logic [NCONS-1:0]          c_release
);

    localparam int NL = W / LANE_W;

    logic [W-1:0]      mem  [0:NBANK*DEPTH-1];
    logic              busy [0:NBANK-1];
    logic [NCONS-1:0]  rel  [0:NBANK-1];    // consumers that have released the bank
    logic [6:0]        cnt  [0:NBANK-1];    // completed rows
    logic [META_W-1:0] meta [0:NBANK-1];
    logic [BKW-1:0]    cp   [0:NCONS-1];    // current bank of each consumer

    function automatic logic [BKW-1:0] nxt(input logic [BKW-1:0] b);
        nxt = (int'(b) == NBANK - 1) ? '0 : b + BKW'(1);
    endfunction

    assign p_ready = !busy[p_ptr];

    always_comb begin
        for (int i = 0; i < NCONS; i++) begin
            c_valid[i]                   = busy[cp[i]] && !rel[cp[i]][i];
            c_rows[i*7 +: 7]             = cnt[cp[i]];
            c_meta[i*META_W +: META_W]   = meta[cp[i]];
        end
    end

    always_ff @(posedge clk) begin
        // memory
        if (wr_en)
            for (int l = 0; l < NL; l++)
                if (wr_lane[l])
                    mem[int'(wr_bank) * DEPTH + int'(wr_row)][l*LANE_W +: LANE_W] <= wr_data[l*LANE_W +: LANE_W];
        for (int i = 0; i < NCONS; i++)
            if (rd_en[i])
                rd_data[i*W +: W] <= mem[int'(cp[i]) * DEPTH + int'(rd_row[i*6 +: 6])];

        // bank bookkeeping
        if (rst) begin
            p_ptr <= '0;
            for (int i = 0; i < NCONS; i++)
                cp[i] <= '0;
            for (int b = 0; b < NBANK; b++) begin
                busy[b] <= 1'b0;
                rel[b]  <= '0;
                cnt[b]  <= '0;
            end
        end else begin
            for (int b = 0; b < NBANK; b++) begin
                logic [NCONS-1:0] rel_n;
                rel_n = rel[b];
                for (int i = 0; i < NCONS; i++)
                    if (c_release[i] && int'(cp[i]) == b)
                        rel_n[i] = 1'b1;
                if (p_alloc && int'(p_ptr) == b) begin
                    // a new image; its first row may be completed in the same cycle
                    busy[b] <= 1'b1;
                    rel[b]  <= '0;
                    cnt[b]  <= (row_done && int'(row_done_bank) == b) ? 7'd1 : 7'd0;
                    meta[b] <= p_meta;
                end else begin
                    rel[b] <= rel_n;
                    if (busy[b] && (&rel_n))
                        busy[b] <= 1'b0;
                    if (set_full && int'(set_full_bank) == b)
                        cnt[b] <= 7'(DEPTH);
                    else if (row_done && int'(row_done_bank) == b)
                        cnt[b] <= cnt[b] + 7'd1;
                end
            end
            if (p_alloc)
                p_ptr <= nxt(p_ptr);
            for (int i = 0; i < NCONS; i++)
                if (c_release[i])
                    cp[i] <= nxt(cp[i]);
        end
    end

    // Protocol checks (simulation only).
    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (!rst) begin
            if (p_alloc && busy[p_ptr])
                $error("%m: p_alloc while bank %0d is busy", p_ptr);
            if (wr_en && !busy[wr_bank] && !(p_alloc && p_ptr == wr_bank))
                $error("%m: write to free bank %0d", wr_bank);
            if (row_done && cnt[row_done_bank] >= 7'(DEPTH) && !(p_alloc && p_ptr == row_done_bank))
                $error("%m: more than %0d rows in bank %0d", DEPTH, row_done_bank);
            for (int i = 0; i < NCONS; i++)
                if (c_release[i] && !c_valid[i])
                    $error("%m: consumer %0d releases without an image", i);
        end
    end
    // synthesis translate_on

endmodule
