# 5 images with random input gaps and output backpressure (30% of the cycles).
# Batch mode: vsim -c -do "do run_stress.do; quit -f"
set ALLOC_DEF ""
do compile.do
vsim tb_vit_stress
run -all
