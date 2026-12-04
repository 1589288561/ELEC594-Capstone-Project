# First test image, all heads kept.
# Batch mode: vsim -c -do "do run_smoke.do; quit -f"
do compile.do
vsim tb_vit_smoke
run -all
