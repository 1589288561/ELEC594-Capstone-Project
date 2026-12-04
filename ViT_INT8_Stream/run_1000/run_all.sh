#!/usr/bin/env bash
# Run every RTL test on the 1000 test images in data/ and collect the results.
# Only Questa is needed (vlib, vlog, vsim): the images and golden outputs in data/ were exported
# beforehand with make_data.py. Everything is written inside this folder (build_*/, logs/,
# results/); the rest of the project is only read.
# Delete this folder to go back to the previous state.
#
#   bash run_1000/run_all.sh                 # from the project root, or from inside run_1000
#   PARALLEL=1 bash run_1000/run_all.sh      # run the simulations at the same time (needs one
#                                            # Questa license per simulation)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
STRESS_N="${STRESS_N:-100}"
PARALLEL="${PARALLEL:-0}"
cd "$HERE"
N="$(tr -d '[:space:]' < data/sample_count.txt)"
mkdir -p logs results
rm -f logs/*.log results/summary.*
cp data/python_golden_accuracy.txt logs/ 2>/dev/null

# Questa commands must be in PATH (not only shell aliases, which a script does not see)
for c in vlib vlog vsim; do
    if ! command -v "$c" > /dev/null 2>&1; then
        echo "'$c' not found in PATH. Run 'type vlib vlog vsim' in your shell: if they are aliases or"
        echo "need a setup script (e.g. 'module load questa' or 'source <questa>/settings.sh'), do that first."
        exit 1
    fi
done

SRC=(row_ram pp_buf dot_pipe div_pipe isqrt_pipe linear_engine ln_engine ln_unit qkv_unit att_unit
     encoder_block frontend final_stage vit_stream_top)
FILES=()
for f in "${SRC[@]}"; do FILES+=("$ROOT/rtl/$f.sv"); done
FILES+=("$ROOT/tb/tb_vit.sv")

# One build folder per hardware configuration, each with its own "work" library. The testbench
# reads ./mem, ./head_masks and ./data relative to the working directory, so each build folder
# gets links to them.
compile() {   # build folder, define
    rm -rf "$1"
    mkdir -p "$1"
    ln -sfn "$ROOT/mem" "$1/mem"
    ln -sfn "$ROOT/head_masks" "$1/head_masks"
    ln -sfn "$HERE/data" "$1/data"
    ( cd "$1" && vlib work && vlog -sv "+incdir+$ROOT/rtl" $2 "${FILES[@]}" ) > "logs/compile_$1.log" 2>&1 \
        || { echo "compile of $1 failed, see logs/compile_$1.log"; exit 1; }
    echo "   $1: compiled"
}
# one build folder per test, so the simulations can also run at the same time
echo "== 1/3 compile (logs/compile_build_<test>.log)"
compile build_smoke ""
compile build_keep_all ""
compile build_prune4 "+define+ALLOC_PRUNE4"
compile build_prune4_generic ""
compile build_stress ""

simulate() {  # test name, build folder, top module, extra vsim options
    ( cd "$2" && vsim -c "$3" $4 -l "$HERE/logs/$1.log" -do "run -all; quit -f" ) > "logs/$1.stdout" 2>&1
    if grep -q "RESULT: PASS" "logs/$1.log" 2>/dev/null; then echo "   $1: PASS"
    else echo "   $1: NOT PASS (see logs/$1.log and logs/$1.stdout)"; fi
}
echo "== 2/3 simulations on $N images (logs/<test>.log); about an hour per 1000 images"
RUNS=("smoke build_smoke tb_vit_smoke"
      "keep_all build_keep_all tb_vit_keep_all -gMAX_SAMPLES=$N"
      "prune4 build_prune4 tb_vit_prune4 -gMAX_SAMPLES=$N"
      "prune4_generic build_prune4_generic tb_vit_prune4 -gMAX_SAMPLES=$N"
      "stress build_stress tb_vit_stress -GMAX_SAMPLES=$STRESS_N")
for r in "${RUNS[@]}"; do
    set -- $r
    name=$1; dir=$2; top=$3; shift 3
    if [ "$PARALLEL" = "1" ]; then simulate "$name" "$dir" "$top" "$*" & else simulate "$name" "$dir" "$top" "$*"; fi
done
wait

echo "== 3/3 summary (results/summary.txt, results/summary.csv)"
KEYS="received_images golden_mismatch_count golden_logits_max_abs_diff label_accuracy float_model_pred_mismatch latency_image_0 latency_all_images cycles_between_results"
field() { grep -m1 "$2 *=" "$1" | sed -E 's/^[^=]*= *//; s/ *$//'; }
total() {     # sum "= a / b ..." over the lines matching $2
    grep "$2" "$1" | awk -F'= ' '{split($2, a, " "); w += a[1]; t += a[3]; n++} END {if (n) print w " / " t; else print "-"}'
}
{
    echo "ViT INT8 streaming RTL, test run on $N images"
    echo "========================================"
    echo "Python golden model on the same images (exported with make_data.py):"
    sed 's/^/  /' data/python_golden_accuracy.txt
    echo
} > results/summary.txt
echo "test,description,result,$(echo $KEYS | tr ' ' ','),stage_rows_wrong,buffer_values_wrong,errors" > results/summary.csv
all=1
while IFS='|' read -r name desc; do
    log="logs/$name.log"
    if [ ! -f "$log" ]; then res="NOT RUN"; elif grep -q "RESULT: PASS" "$log"; then res="PASS"; else res="NOT PASS"; fi
    [ "$res" = "PASS" ] || all=0
    line="$name,$desc,$res"
    {
        echo "[$res] $name: $desc"
        if [ -f "$log" ]; then
            for k in $KEYS; do v="$(field "$log" "$k")"; printf "    %-28s %s\n" "$k" "${v:--}"; line="$line,${v:--}"; done
            s="$(total "$log" "stage check image 0")"; b="$(total "$log" "buffer check image 0")"; e="$(grep -c '\*\* Error' "$log")"
            printf "    %-28s %s\n    %-28s %s\n    %-28s %s\n" stage_rows_wrong "$s" buffer_values_wrong "$b" errors "$e"
            line="$line,$s,$b,$e"
        fi
        echo
    } >> results/summary.txt
    echo "$line" >> results/summary.csv
done <<'LIST'
smoke|first image; all heads; all-heads hardware
keep_all|all heads; all-heads hardware
prune4|4 heads pruned; pruned hardware
prune4_generic|4 heads pruned; all-heads hardware
stress|all heads; 30% random input gaps and output backpressure
LIST
if [ "$all" = "1" ]; then echo "OVERALL: ALL PASS" >> results/summary.txt; else echo "OVERALL: NOT ALL PASS (see logs/)" >> results/summary.txt; fi
cat results/summary.txt
