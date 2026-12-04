// Pipelined integer square root: root = floor(sqrt(x)), x < 2^IN_W (IN_W even).
// Digit by digit: each stage brings down two bits of x and decides one bit of the root.
// A new value can enter every cycle. Latency IN_W/2 + 1 cycles. in_tag travels with the data.
module isqrt_pipe #(
    parameter int IN_W  = 32,
    parameter int TAG_W = 1
) (
    input  logic              clk,
    input  logic              rst,
    input  logic              in_valid,
    input  logic [TAG_W-1:0]  in_tag,
    input  logic [IN_W-1:0]   x,
    output logic              out_valid,
    output logic [TAG_W-1:0]  out_tag,
    output logic [IN_W/2-1:0] root
);

    localparam int S   = IN_W / 2;     // number of root bits = stages
    localparam int R_W = S + 2;        // remainder < 2 * root + 1 < 2^(S+1)

    logic [R_W-1:0]   rem [0:S];
    logic [S-1:0]     rt  [0:S];
    logic [IN_W-1:0]  xs  [0:S];
    logic             v   [0:S];
    logic [TAG_W-1:0] tg  [0:S];

    always_ff @(posedge clk) begin
        rem[0] <= '0;
        rt[0]  <= '0;
        xs[0]  <= x;
        tg[0]  <= in_tag;
        for (int s = 0; s < S; s++) begin
            logic [R_W+1:0] r2, trial;
            r2    = {rem[s], xs[s][IN_W-1-2*s -: 2]};
            trial = {rt[s], 2'b01};
            if (r2 >= trial) begin
                rem[s+1] <= R_W'(r2 - trial);
                rt[s+1]  <= {rt[s][S-2:0], 1'b1};
            end else begin
                rem[s+1] <= R_W'(r2);
                rt[s+1]  <= {rt[s][S-2:0], 1'b0};
            end
            xs[s+1] <= xs[s];
            tg[s+1] <= tg[s];
        end
        if (rst) begin
            for (int s = 0; s <= S; s++)
                v[s] <= 1'b0;
        end else begin
            v[0] <= in_valid;
            for (int s = 0; s < S; s++)
                v[s+1] <= v[s];
        end
    end

    assign out_valid = v[S];
    assign out_tag   = tg[S];
    assign root      = rt[S];

endmodule
