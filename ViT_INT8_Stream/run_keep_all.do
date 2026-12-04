# All exported test images, all heads kept (keep_all hardware configuration).
# Batch mode: vsim -c -do "do run_keep_all.do; quit -f"
set ALLOC_DEF ""
do compile.do
vsim tb_vit_keep_all
run -all
