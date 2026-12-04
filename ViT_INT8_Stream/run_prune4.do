# All exported test images, 4 heads pruned (head_masks/prune4.txt), with the hardware
# configuration chosen for this mask (rtl/alloc_params.vh, ALLOC_PRUNE4).
# Batch mode: vsim -c -do "do run_prune4.do; quit -f"
set ALLOC_DEF "+define+ALLOC_PRUNE4"
do compile.do
vsim tb_vit_prune4
run -all
