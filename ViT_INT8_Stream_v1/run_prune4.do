# All exported test images, 4 heads pruned (head_masks/prune4.txt).
# Batch mode: vsim -c -do "do run_prune4.do; quit -f"
do compile.do
vsim tb_vit_prune4
run -all
