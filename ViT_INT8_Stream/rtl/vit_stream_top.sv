`include "int8_params.vh"
`include "alloc_params.vh"

// INT8 ViT, streaming version. Raw image in (28 rows of 28 pixels), logits and class out.
//
//   pixels -> frontend -> block 1 -> ... -> block 6 -> final_stage -> logits, class
//
// Neighbouring stages are connected by valid/ready streams of token rows (50 rows of 64
// INT8 values per image) that carry the image id. Inside a block the units run at the same
// time on consecutive heads and images (encoder_block.sv), and a block passes each token on
// as soon as it is finished, so several images are in the pipeline at once.
//
// head_mask[b*4 + h] = 1 keeps head h of block b + 1 (configuration input; a block samples
// its four bits when an image enters it). Pruned heads are skipped.
// The parallelism of every unit comes from alloc_params.vh (python/alloc_search.py): one
// set per head mask, chosen at compile time (+define+ALLOC_<MASK>, default keep_all).
// MEM_ROOT: folder with the ROM files written by python/export_rtl_data.py.
module vit_stream_top #(
    parameter MEM_ROOT = "./mem"
) (
    input  logic                         clk,
    input  logic                         rst,
    input  logic [`BLOCKS*`HEADS-1:0]    head_mask,

    input  logic                         px_valid,
    output logic                         px_ready,
    input  logic [15:0]                  px_id,
    input  logic [`IMG_ROW_W-1:0]        px_data,

    output logic                         res_valid,
    input  logic                         res_ready,
    output logic [15:0]                  res_id,
    output logic signed [`VEC_LOGIT_W-1:0] logits_flat,
    output logic [3:0]                   pred_class
);

    localparam int QC_A  [`BLOCKS] = `ALLOC_QC;
    localparam int KEY_A [`BLOCKS] = `ALLOC_KEYS;
    localparam int PVC_A [`BLOCKS] = `ALLOC_PVC;
    localparam int F1C_A [`BLOCKS] = `ALLOC_F1C;
    localparam int F2C_A [`BLOCKS] = `ALLOC_F2C;

    // s_*[0]: frontend -> block 1, s_*[b]: block b -> block b + 1, s_*[6]: block 6 -> final
    logic              s_valid [0:`BLOCKS];
    logic              s_ready [0:`BLOCKS];
    logic [15:0]       s_id    [0:`BLOCKS];
    logic [`ROW_W-1:0] s_data  [0:`BLOCKS];

    frontend #(.MEM_DIR({MEM_ROOT, "/patch_embed"}), .PEC(`ALLOC_PEC)) u_front (
        .clk(clk), .rst(rst),
        .px_valid(px_valid), .px_ready(px_ready), .px_id(px_id), .px_data(px_data),
        .out_valid(s_valid[0]), .out_ready(s_ready[0]), .out_id(s_id[0]), .out_data(s_data[0]));

    genvar gb;
    generate
        for (gb = 0; gb < `BLOCKS; gb++) begin : g_block
            localparam logic [7:0] DIGIT = 8'(49 + gb);       // "1" .. "6"
            encoder_block #(.MEM_DIR({MEM_ROOT, "/block", DIGIT}),
                            .QC(QC_A[gb]), .KEYS(KEY_A[gb]), .PVC(PVC_A[gb]),
                            .F1C(F1C_A[gb]), .F2C(F2C_A[gb])) u_block (
                .clk(clk), .rst(rst),
                .head_mask(head_mask[gb*`HEADS +: `HEADS]),
                .in_valid(s_valid[gb]), .in_ready(s_ready[gb]), .in_id(s_id[gb]), .in_data(s_data[gb]),
                .out_valid(s_valid[gb+1]), .out_ready(s_ready[gb+1]), .out_id(s_id[gb+1]), .out_data(s_data[gb+1]));
        end
    endgenerate

    final_stage #(.MEM_DIR({MEM_ROOT, "/final"})) u_final (
        .clk(clk), .rst(rst),
        .in_valid(s_valid[`BLOCKS]), .in_ready(s_ready[`BLOCKS]), .in_id(s_id[`BLOCKS]), .in_data(s_data[`BLOCKS]),
        .res_valid(res_valid), .res_ready(res_ready), .res_id(res_id),
        .logits_flat(logits_flat), .pred_class(pred_class));

endmodule
