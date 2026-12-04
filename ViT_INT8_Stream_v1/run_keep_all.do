# All exported test images, all heads kept.
# Batch mode: vsim -c -do "do run_keep_all.do; quit -f"
do compile.do
vsim tb_vit_keep_all
run -all
