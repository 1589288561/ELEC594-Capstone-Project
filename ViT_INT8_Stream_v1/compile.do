# Compile the RTL and the testbench into library work. Run from the project root.
if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vlog -sv +incdir+./rtl \
    ./rtl/row_ram.sv \
    ./rtl/dot_pipe.sv \
    ./rtl/div_pipe.sv \
    ./rtl/isqrt_pipe.sv \
    ./rtl/linear_engine.sv \
    ./rtl/ln_engine.sv \
    ./rtl/head_engine.sv \
    ./rtl/encoder_block.sv \
    ./rtl/frontend.sv \
    ./rtl/final_stage.sv \
    ./rtl/vit_stream_top.sv \
    ./tb/tb_vit.sv
