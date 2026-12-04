// Pipelined unsigned restoring divider: q = floor(num / den), one quotient bit per stage.
// Requires num < den * 2^Q_W (the quotient fits in Q_W bits); python/stream_model.py checks
// that this holds for every value the model produces. A new division can enter every cycle.
// Latency Q_W + 1 cycles (one input register, then Q_W stages). in_tag travels with the data.
module div_pipe #(
    parameter int N_W   = 16,
    parameter int D_W   = 14,
    parameter int Q_W   = 8,
    parameter int TAG_W = 1
) (
    input  logic             clk,
    input  logic             rst,
    input  logic             in_valid,
    input  logic [TAG_W-1:0] in_tag,
    input  logic [N_W-1:0]   num,
    input  logic [D_W-1:0]   den,
    output logic             out_valid,
    output logic [TAG_W-1:0] out_tag,
    output logic [Q_W-1:0]   q
);

    localparam int R_W = D_W + 1;    // partial remainder, < 2 * den

    // Stage s (s = 0 .. Q_W) holds the remainder after s quotient bits, the numerator bits
    // still to be brought down, the divisor and the quotient bits found so far.
    logic [R_W-1:0]   rem  [0:Q_W];
    logic [Q_W-1:0]   low  [0:Q_W];
    logic [D_W-1:0]   dv   [0:Q_W];
    logic [Q_W-1:0]   qb   [0:Q_W];
    logic             v    [0:Q_W];
    logic [TAG_W-1:0] tg   [0:Q_W];

    always_ff @(posedge clk) begin
        // Input register: the top N_W - Q_W numerator bits are the starting remainder.
        rem[0] <= R_W'(num >> Q_W);
        low[0] <= num[Q_W-1:0];
        dv[0]  <= den;
        qb[0]  <= '0;
        tg[0]  <= in_tag;
        for (int s = 0; s < Q_W; s++) begin
            logic [R_W:0] t;
            t = {rem[s], low[s][Q_W-1-s]};
            if (t >= {1'b0, 1'b0, dv[s]}) begin
                rem[s+1] <= R_W'(t - {1'b0, 1'b0, dv[s]});
                qb[s+1]  <= {qb[s][Q_W-2:0], 1'b1};
            end else begin
                rem[s+1] <= R_W'(t);
                qb[s+1]  <= {qb[s][Q_W-2:0], 1'b0};
            end
            low[s+1] <= low[s];
            dv[s+1]  <= dv[s];
            tg[s+1]  <= tg[s];
        end
        if (rst) begin
            for (int s = 0; s <= Q_W; s++)
                v[s] <= 1'b0;
        end else begin
            v[0] <= in_valid;
            for (int s = 0; s < Q_W; s++)
                v[s+1] <= v[s];
        end
    end

    assign out_valid = v[Q_W];
    assign out_tag   = tg[Q_W];
    assign q         = qb[Q_W];

endmodule
