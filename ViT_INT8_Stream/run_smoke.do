# First test image, all heads kept (keep_all hardware configuration).
# Batch mode: vsim -c -do "do run_smoke.do; quit -f"
set ALLOC_DEF ""
do compile.do
vsim tb_vit_smoke
run -all
