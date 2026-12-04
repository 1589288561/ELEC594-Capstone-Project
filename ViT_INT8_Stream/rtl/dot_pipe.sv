// Pipelined dot product of N signed 8-bit pairs:  sum = a[0]*b[0] + ... + a[N-1]*b[N-1].
// Stage 0 registers the N products, then one adder-tree level per stage (N is padded with
// zeros to the next power of two). A new pair of vectors can enter every cycle.
// Latency LAT = 1 + clog2(N) cycles. in_tag travels with the data and comes out with sum.
module dot_pipe #(
    parameter int N     = 64,
    parameter int ACC_W = 32,
    parameter int TAG_W = 1
) (
    input  logic                    clk,
    input  logic                    rst,
    input  logic                    in_valid,
    input  logic [TAG_W-1:0]        in_tag,
    input  logic [N*8-1:0]          a,
    input  logic [N*8-1:0]          b,
    output logic                    out_valid,
    output logic [TAG_W-1:0]        out_tag,
    output logic signed [ACC_W-1:0] sum
);

    localparam int L  = (N > 1) ? $clog2(N) : 0;
    localparam int NP = 1 << L;

    logic signed [ACC_W-1:0] lvl [0:L][0:NP-1];
    logic                    v   [0:L];
    logic [TAG_W-1:0]        tg  [0:L];

    always_ff @(posedge clk) begin
        // Data path (no reset).
        tg[0] <= in_tag;
        for (int i = 0; i < NP; i++)
            if (i < N)
                lvl[0][i] <= $signed(a[i*8 +: 8]) * $signed(b[i*8 +: 8]);   // ACC_W-bit product
            else
                lvl[0][i] <= '0;
        for (int l = 0; l < L; l++) begin
            tg[l+1] <= tg[l];
            for (int i = 0; i < (NP >> (l + 1)); i++)
                lvl[l+1][i] <= lvl[l][2*i] + lvl[l][2*i+1];
        end
        // Valid bits.
        if (rst) begin
            for (int l = 0; l <= L; l++)
                v[l] <= 1'b0;
        end else begin
            v[0] <= in_valid;
            for (int l = 0; l < L; l++)
                v[l+1] <= v[l];
        end
    end

    assign out_valid = v[L];
    assign out_tag   = tg[L];
    assign sum       = lvl[L][0];

endmodule
