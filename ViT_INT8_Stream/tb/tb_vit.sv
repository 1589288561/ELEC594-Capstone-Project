`timescale 1ns/1ps
`include "int8_params.vh"

// Testbench of the streaming INT8 ViT (rtl/vit_stream_top.sv).
//
// Sends the exported test images (28 rows of 28 pixels each, valid/ready) and checks every
// result against the Python INT8 golden model python/vit_int8.py: all ten logits and the
// class must be identical. Results are matched by image id.
//
// Checks and measurements:
//   - scoreboard: mismatches, missing results, duplicate results, timeout
//   - stage check for image 0: the token rows leaving the frontend and every block are
//     compared with the golden intermediate values in DATA_ROOT/<CASE>/debug/
//     (embed.txt, b1.res2.txt .. b6.res2.txt); the first wrong row of each stage is reported
//   - buffer check for image 0: every value written into the buffers of every block
//     (LayerNorm1, context, residual 1, LayerNorm2, FC1 + GELU) is compared with
//     bN.ln1, bN.ctx, bN.res1, bN.ln2, bN.gelu (module buf_check, summary at the end)
//   - latency of every image (first pixel row accepted -> result accepted) and the cycles
//     between consecutive results
//   - STALL_PCT > 0: random gaps on the input and random backpressure on the output
//
// Files read from DATA_ROOT: sample_count.txt, image_input.txt, label.txt,
// <CASE>/golden_logits.txt, <CASE>/golden_pred.txt, <CASE>/float_pred.txt, <CASE>/debug/;
// head mask: head_masks/<CASE>.txt. ROM files: MEM_ROOT (python/export_rtl_data.py).
module tb_vit_common #(
    parameter string  DATA_ROOT   = "./data",
    parameter         MEM_ROOT    = "./mem",
    parameter string  CASE_NAME   = "keep_all",
    parameter integer MAX_SAMPLES = 100,
    parameter integer STALL_PCT   = 0,
    parameter integer TIMEOUT     = 2000000
);

    localparam string HEAD_MASK_FILE = {"./head_masks/", CASE_NAME, ".txt"};
    localparam integer NSTREAM = `BLOCKS + 1;            // frontend output + 6 block outputs

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic [`BLOCKS*`HEADS-1:0] head_mask;
    logic px_valid, px_ready;
    logic [15:0] px_id;
    logic [`IMG_ROW_W-1:0] px_data;
    logic res_valid, res_ready;
    logic [15:0] res_id;
    logic signed [`VEC_LOGIT_W-1:0] logits_flat;
    logic [3:0] pred_class;

    vit_stream_top #(.MEM_ROOT(MEM_ROOT)) dut (
        .clk(clk), .rst(rst), .head_mask(head_mask),
        .px_valid(px_valid), .px_ready(px_ready), .px_id(px_id), .px_data(px_data),
        .res_valid(res_valid), .res_ready(res_ready), .res_id(res_id),
        .logits_flat(logits_flat), .pred_class(pred_class));

    always #5 clk = ~clk;

    // ------------------------------------------------------------ buffer checks (image 0)
    genvar gi;
    generate
        for (gi = 0; gi < `BLOCKS; gi++) begin : g_chk
            buf_check #(.N(`D), .DIR({DATA_ROOT, "/", CASE_NAME, "/debug"}), .BLK(gi + 1), .NAME("ln1")) c_ln1 (
                .clk(clk), .wr_en(dut.g_block[gi].u_block.u_h1.wr_en), .wr_bank(dut.g_block[gi].u_block.u_h1.wr_bank),
                .wr_row(dut.g_block[gi].u_block.u_h1.wr_row), .wr_lane(dut.g_block[gi].u_block.u_h1.wr_lane),
                .wr_data(dut.g_block[gi].u_block.u_h1.wr_data),
                .id0(dut.g_block[gi].u_block.u_h1.meta[0][19:4]), .id1(dut.g_block[gi].u_block.u_h1.meta[1][19:4]));
            buf_check #(.N(`D), .DIR({DATA_ROOT, "/", CASE_NAME, "/debug"}), .BLK(gi + 1), .NAME("ctx")) c_ctx (
                .clk(clk), .wr_en(dut.g_block[gi].u_block.u_c.wr_en), .wr_bank(dut.g_block[gi].u_block.u_c.wr_bank),
                .wr_row(dut.g_block[gi].u_block.u_c.wr_row), .wr_lane(dut.g_block[gi].u_block.u_c.wr_lane),
                .wr_data(dut.g_block[gi].u_block.u_c.wr_data),
                .id0(dut.g_block[gi].u_block.u_c.meta[0][19:4]), .id1(dut.g_block[gi].u_block.u_c.meta[1][19:4]));
            buf_check #(.N(`D), .DIR({DATA_ROOT, "/", CASE_NAME, "/debug"}), .BLK(gi + 1), .NAME("res1")) c_res1 (
                .clk(clk), .wr_en(dut.g_block[gi].u_block.u_r1.wr_en), .wr_bank(dut.g_block[gi].u_block.u_r1.wr_bank),
                .wr_row(dut.g_block[gi].u_block.u_r1.wr_row), .wr_lane(dut.g_block[gi].u_block.u_r1.wr_lane),
                .wr_data(dut.g_block[gi].u_block.u_r1.wr_data),
                .id0(dut.g_block[gi].u_block.u_r1.meta[0][19:4]), .id1(dut.g_block[gi].u_block.u_r1.meta[1][19:4]));
            buf_check #(.N(`D), .DIR({DATA_ROOT, "/", CASE_NAME, "/debug"}), .BLK(gi + 1), .NAME("ln2")) c_ln2 (
                .clk(clk), .wr_en(dut.g_block[gi].u_block.u_h2.wr_en), .wr_bank(dut.g_block[gi].u_block.u_h2.wr_bank),
                .wr_row(dut.g_block[gi].u_block.u_h2.wr_row), .wr_lane(dut.g_block[gi].u_block.u_h2.wr_lane),
                .wr_data(dut.g_block[gi].u_block.u_h2.wr_data),
                .id0(dut.g_block[gi].u_block.u_h2.meta[0][19:4]), .id1(dut.g_block[gi].u_block.u_h2.meta[1][19:4]));
            buf_check #(.N(`DFF), .DIR({DATA_ROOT, "/", CASE_NAME, "/debug"}), .BLK(gi + 1), .NAME("gelu")) c_gelu (
                .clk(clk), .wr_en(dut.g_block[gi].u_block.u_g.wr_en), .wr_bank(dut.g_block[gi].u_block.u_g.wr_bank),
                .wr_row(dut.g_block[gi].u_block.u_g.wr_row), .wr_lane(dut.g_block[gi].u_block.u_g.wr_lane),
                .wr_data(dut.g_block[gi].u_block.u_g.wr_data),
                .id0(dut.g_block[gi].u_block.u_g.meta[0][19:4]), .id1(dut.g_block[gi].u_block.u_g.meta[1][19:4]));
        end
    endgenerate

    // ------------------------------------------------------------ test data
    logic [7:0] img      [0:MAX_SAMPLES-1][0:`IMG*`IMG-1];
    integer golden_logit [0:MAX_SAMPLES-1][0:`N_CLASSES-1];
    integer golden_pred  [0:MAX_SAMPLES-1];
    integer float_pred   [0:MAX_SAMPLES-1];
    integer labels       [0:MAX_SAMPLES-1];
    integer dbg          [0:NSTREAM-1][0:`T*`D-1];
    bit     dbg_ok       [0:NSTREAM-1];
    integer sample_count;

    task automatic open_file(input string path, output integer fd);
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("ERROR: cannot open %s", path);
            $finish;
        end
    endtask

    task automatic read_int(input integer fd, input string what, output integer val);
        integer r;
        r = $fscanf(fd, "%d", val);
        if (r != 1) begin
            $display("ERROR: reading %s", what);
            $finish;
        end
    endtask

    task automatic load_data;
        integer fd, fdx, fdl, fdg, fdp, fdf, s, i, v;
        string name;
        open_file({DATA_ROOT, "/sample_count.txt"}, fd);
        read_int(fd, "sample_count", sample_count);
        $fclose(fd);
        if (sample_count > MAX_SAMPLES)
            sample_count = MAX_SAMPLES;
        open_file({DATA_ROOT, "/image_input.txt"}, fdx);
        open_file({DATA_ROOT, "/label.txt"}, fdl);
        open_file({DATA_ROOT, "/", CASE_NAME, "/golden_logits.txt"}, fdg);
        open_file({DATA_ROOT, "/", CASE_NAME, "/golden_pred.txt"}, fdp);
        open_file({DATA_ROOT, "/", CASE_NAME, "/float_pred.txt"}, fdf);
        for (s = 0; s < sample_count; s++) begin
            for (i = 0; i < `IMG * `IMG; i++) begin
                read_int(fdx, "image_input", v);
                img[s][i] = v[7:0];
            end
            for (i = 0; i < `N_CLASSES; i++)
                read_int(fdg, "golden_logits", golden_logit[s][i]);
            read_int(fdp, "golden_pred", golden_pred[s]);
            read_int(fdf, "float_pred", float_pred[s]);
            read_int(fdl, "label", labels[s]);
        end
        $fclose(fdx); $fclose(fdl); $fclose(fdg); $fclose(fdp); $fclose(fdf);

        // head mask
        open_file(HEAD_MASK_FILE, fd);
        for (i = 0; i < `BLOCKS * `HEADS; i++) begin
            read_int(fd, "head mask", v);
            head_mask[i] = v[0];
        end
        $fclose(fd);

        // golden token rows of image 0 after the frontend and after every block
        for (s = 0; s < NSTREAM; s++) begin
            name = (s == 0) ? "embed" : $sformatf("b%0d.res2", s);
            fd = $fopen({DATA_ROOT, "/", CASE_NAME, "/debug/", name, ".txt"}, "r");
            dbg_ok[s] = (fd != 0);
            if (fd != 0) begin
                for (i = 0; i < `T * `D; i++)
                    read_int(fd, name, dbg[s][i]);
                $fclose(fd);
            end
        end
    endtask

    // ------------------------------------------------------------ scoreboard and statistics
    integer cycles;
    integer send_img, send_row, recv_count, last_recv_cycle;
    integer golden_mismatch, float_mismatch, label_correct, duplicates, max_logit_diff;
    integer start_cycle [0:MAX_SAMPLES-1];
    integer done_cycle  [0:MAX_SAMPLES-1];
    bit     received    [0:MAX_SAMPLES-1];
    integer stage_row   [0:NSTREAM-1];        // rows of image 0 seen on each stream
    integer stage_bad   [0:NSTREAM-1];        // wrong rows of image 0 on each stream

    task automatic check_result;
        integer id, c, d, diff;
        id = res_id;
        if (id >= sample_count) begin
            $display("ERROR: result with unknown image id %0d", id);
            golden_mismatch++;
            return;
        end
        if (received[id]) begin
            $display("ERROR: duplicate result for image %0d", id);
            duplicates++;
            return;
        end
        received[id]   = 1'b1;
        done_cycle[id] = cycles + 1;            // the transfer completes at the next edge
        diff = 0;
        for (c = 0; c < `N_CLASSES; c++) begin
            d = $signed(logits_flat[c*`LOGIT_W +: `LOGIT_W]) - golden_logit[id][c];
            if (d < 0) d = -d;
            if (d > diff) diff = d;
        end
        if (diff > max_logit_diff) max_logit_diff = diff;
        if (pred_class == labels[id][3:0]) label_correct++;
        if (pred_class != float_pred[id][3:0]) float_mismatch++;
        if (diff != 0 || pred_class != golden_pred[id][3:0]) begin
            golden_mismatch++;
            $display("MISMATCH image=%0d label=%0d golden_pred=%0d rtl_pred=%0d logits_max_diff=%0d  (cycle %0d)",
                     id, labels[id], golden_pred[id], pred_class, diff, cycles + 1);
        end else begin
            $display("PASS     image=%0d label=%0d pred=%0d latency=%0d cycles", id, labels[id], pred_class,
                     done_cycle[id] - start_cycle[id]);
        end
        recv_count++;
        last_recv_cycle = cycles + 1;
    endtask

    // Token rows of image 0: compare with the golden intermediate values.
    task automatic check_stage_rows;
        integer s, i, r, bad_lane;
        for (s = 0; s < NSTREAM; s++) begin
            if (dut.s_valid[s] && dut.s_ready[s] && dut.s_id[s] == 16'd0 && dbg_ok[s] && stage_row[s] < `T) begin
                r = stage_row[s];
                bad_lane = -1;
                for (i = `D - 1; i >= 0; i--)
                    if ($signed(dut.s_data[s][i*8 +: 8]) != dbg[s][r*`D + i])
                        bad_lane = i;
                if (bad_lane >= 0) begin
                    if (stage_bad[s] == 0)
                        $display("STAGE MISMATCH image 0, %s, token %0d, element %0d: rtl=%0d golden=%0d",
                                 (s == 0) ? "frontend" : $sformatf("block %0d", s), r, bad_lane,
                                 $signed(dut.s_data[s][bad_lane*8 +: 8]), dbg[s][r*`D + bad_lane]);
                    stage_bad[s]++;
                end
                stage_row[s]++;
            end
        end
    endtask

    // ------------------------------------------------------------ stimulus
    initial begin
        integer i, s, lat, lat_min, lat_max;
        real lat_sum;
        bit px_fire, res_fire;

        px_valid  = 1'b0;
        px_id     = '0;
        px_data   = '0;
        res_ready = 1'b0;
        head_mask = '0;

        load_data();
        for (s = 0; s < MAX_SAMPLES; s++) received[s] = 1'b0;
        for (s = 0; s < NSTREAM; s++) begin stage_row[s] = 0; stage_bad[s] = 0; end
        cycles = 0; send_img = 0; send_row = 0; recv_count = 0; last_recv_cycle = 0;
        golden_mismatch = 0; float_mismatch = 0; label_correct = 0; duplicates = 0; max_logit_diff = 0;

        repeat (5) @(posedge clk);
        rst = 1'b0;

        $display("");
        $display("======== ViT INT8 STREAMING CHECK ========");
        $display("case=%s  head_mask=%s  images=%0d  stall_pct=%0d", CASE_NAME, HEAD_MASK_FILE, sample_count, STALL_PCT);

        while (recv_count < sample_count && (cycles - last_recv_cycle) < TIMEOUT) begin
            @(negedge clk);
            // drive the input (one image row per transfer)
            if (send_img < sample_count && !(STALL_PCT > 0 && $urandom_range(0, 99) < STALL_PCT)) begin
                px_valid = 1'b1;
                px_id    = send_img[15:0];
                for (i = 0; i < `IMG; i++)
                    px_data[i*8 +: 8] = img[send_img][send_row*`IMG + i];
            end else begin
                px_valid = 1'b0;
            end
            res_ready = !(STALL_PCT > 0 && $urandom_range(0, 99) < STALL_PCT);
            #1;
            px_fire  = px_valid && px_ready;
            res_fire = res_valid && res_ready;
            check_stage_rows();
            if (res_fire)
                check_result();
            @(posedge clk);
            cycles++;
            if (px_fire) begin
                if (send_row == 0)
                    start_cycle[send_img] = cycles;
                if (send_row == `IMG - 1) begin
                    send_row = 0;
                    send_img++;
                end else begin
                    send_row++;
                end
            end
        end

        // ------------------------------------------------------------ summary
        lat_sum = 0.0; lat_min = 0; lat_max = 0;
        for (s = 0; s < sample_count; s++)
            if (received[s]) begin
                lat = done_cycle[s] - start_cycle[s];
                lat_sum += lat;
                if (s == 0 || lat < lat_min) lat_min = lat;
                if (lat > lat_max) lat_max = lat;
            end

        $display("");
        $display("======== SUMMARY ========");
        $display("received_images             = %0d / %0d", recv_count, sample_count);
        $display("golden_mismatch_count       = %0d", golden_mismatch);
        $display("golden_logits_max_abs_diff  = %0d", max_logit_diff);
        $display("duplicate_results           = %0d", duplicates);
        $display("float_model_pred_mismatch   = %0d", float_mismatch);
        $display("label_accuracy              = %0d / %0d", label_correct, recv_count);
        for (s = 0; s < NSTREAM; s++)
            if (dbg_ok[s])
                $display("stage check image 0, %-9s = %0d / %0d rows wrong", (s == 0) ? "frontend" : $sformatf("block %0d", s),
                         stage_bad[s], stage_row[s]);
        if (recv_count > 0) begin
            $display("latency_image_0             = %0d cycles", done_cycle[0] - start_cycle[0]);
            $display("latency_all_images          = min %0d  avg %0.1f  max %0d cycles", lat_min, lat_sum / recv_count, lat_max);
        end
        if (recv_count > 1)
            $display("cycles_between_results      = %0.1f (first to last result / %0d)",
                     real'(last_recv_cycle - done_cycle[0]) / (recv_count - 1), recv_count - 1);
        if (recv_count < sample_count)
            $display("TIMEOUT: no result for %0d cycles", TIMEOUT);
        if (recv_count == sample_count && golden_mismatch == 0 && duplicates == 0)
            $display("RESULT: PASS (RTL matches the Python INT8 model bit-exactly)");
        else
            $display("RESULT: FAIL");
        $finish;
    end

endmodule

// Compares the values written into one buffer of one block for image 0 with the golden
// intermediate tensor DIR/b<BLK>.<NAME>.txt (50 rows of N values). Prints the first wrong
// value and, at the end of the simulation, how many values were checked and wrong.
module buf_check #(
    parameter int    N    = 64,
    parameter string DIR  = "./data/keep_all/debug",
    parameter int    BLK  = 1,
    parameter string NAME = "ln1"
) (
    input logic           clk,
    input logic           wr_en,
    input logic           wr_bank,
    input logic [5:0]     wr_row,
    input logic [N-1:0]   wr_lane,
    input logic [N*8-1:0] wr_data,
    input logic [15:0]    id0,
    input logic [15:0]    id1
);
    integer gold [0:`T*N-1];
    bit     ok;
    integer checked = 0, wrong = 0;
    string  fname;

    initial begin
        integer fd, i, r;
        fname = $sformatf("%s/b%0d.%s.txt", DIR, BLK, NAME);
        fd = $fopen(fname, "r");
        ok = (fd != 0);
        if (ok) begin
            for (i = 0; i < `T * N; i++)
                r = $fscanf(fd, "%d", gold[i]);
            $fclose(fd);
        end
    end

    always @(negedge clk) begin
        if (ok && wr_en && ((wr_bank ? id1 : id0) == 16'd0)) begin
            for (int l = 0; l < N; l++)
                if (wr_lane[l]) begin
                    checked++;
                    if ($signed(wr_data[l*8 +: 8]) != gold[int'(wr_row)*N + l]) begin
                        if (wrong == 0)
                            $display("BUFFER MISMATCH image 0, block %0d, %s, token %0d, element %0d: rtl=%0d golden=%0d",
                                     BLK, NAME, wr_row, l, $signed(wr_data[l*8 +: 8]), gold[int'(wr_row)*N + l]);
                        wrong++;
                    end
                end
        end
    end

    final
        if (ok)
            $display("buffer check image 0, block %0d, %-4s = %0d / %0d values wrong", BLK, NAME, wrong, checked);
endmodule

// Single image, all heads kept.
module tb_vit_smoke;
    tb_vit_common #(.CASE_NAME("keep_all"), .MAX_SAMPLES(1)) run();
endmodule

// All exported images, all heads kept.
module tb_vit_keep_all;
    tb_vit_common #(.CASE_NAME("keep_all")) run();
endmodule

// All exported images, 4 heads pruned (head_masks/prune4.txt).
module tb_vit_prune4;
    tb_vit_common #(.CASE_NAME("prune4")) run();
endmodule

// A few images with random input gaps and output backpressure.
module tb_vit_stress;
    tb_vit_common #(.CASE_NAME("keep_all"), .MAX_SAMPLES(5), .STALL_PCT(30)) run();
endmodule
