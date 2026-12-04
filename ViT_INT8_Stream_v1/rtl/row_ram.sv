// Simple dual-port RAM for the on-chip buffers (maps to block RAM): one read port with a
// registered output (data one cycle after rd_en) and one write port with per-lane write
// enables (lanes of LANE_W bits, like byte enables). A read of a row that is written in the
// same cycle returns the old contents.
module row_ram #(
    parameter int W      = 512,
    parameter int DEPTH  = 50,
    parameter int LANE_W = 8
) (
    input  logic                     clk,
    input  logic                     rd_en,
    input  logic [$clog2(DEPTH)-1:0] rd_addr,
    output logic [W-1:0]             rd_data,
    input  logic                     wr_en,
    input  logic [$clog2(DEPTH)-1:0] wr_addr,
    input  logic [W/LANE_W-1:0]      wr_lane,
    input  logic [W-1:0]             wr_data
);

    localparam int NL = W / LANE_W;

    logic [W-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (wr_en)
            for (int i = 0; i < NL; i++)
                if (wr_lane[i])
                    mem[wr_addr][i*LANE_W +: LANE_W] <= wr_data[i*LANE_W +: LANE_W];
        if (rd_en)
            rd_data <= mem[rd_addr];
    end

endmodule
