# Compile the RTL and the testbench into library work. Run from the project root.
# The unit parallelism comes from rtl/alloc_params.vh: set ALLOC_DEF before "do compile.do"
# to select the configuration of a head mask, e.g. set ALLOC_DEF +define+ALLOC_PRUNE4
# (the run_*.do scripts do this); without it the keep_all configuration is used.
if {![info exists ALLOC_DEF]} {
    set ALLOC_DEF ""
}
if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vlog -sv +incdir+./rtl {*}$ALLOC_DEF \
    ./rtl/row_ram.sv \
    ./rtl/pp_buf.sv \
    ./rtl/dot_pipe.sv \
    ./rtl/div_pipe.sv \
    ./rtl/isqrt_pipe.sv \
    ./rtl/linear_engine.sv \
    ./rtl/ln_engine.sv \
    ./rtl/ln_unit.sv \
    ./rtl/qkv_unit.sv \
    ./rtl/att_unit.sv \
    ./rtl/encoder_block.sv \
    ./rtl/frontend.sv \
    ./rtl/final_stage.sv \
    ./rtl/vit_stream_top.sv \
    ./tb/tb_vit.sv
