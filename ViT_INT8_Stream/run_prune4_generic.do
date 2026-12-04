# All exported test images, 4 heads pruned, on the keep_all hardware configuration
# (the same hardware for every mask; pruned heads are skipped at run time).
# Batch mode: vsim -c -do "do run_prune4_generic.do; quit -f"
set ALLOC_DEF ""
do compile.do
vsim tb_vit_prune4
run -all
