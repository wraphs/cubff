#!/bin/bash
# Ocupação alcançada x teórica (Nsight Compute) nas três versões, GPU 0.
# Cenário pre: sopa aleatória (semente 42). Cenário post: checkpoint da época 2048.
set -uo pipefail
cd ~/cubff-perf
OUT=perf/results/ncu; mkdir -p "$OUT"
M=sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,launch__registers_per_thread,launch__block_size,launch__grid_size,gpu__time_duration.sum,launch__occupancy_limit_registers,launch__occupancy_limit_blocks,launch__occupancy_limit_warps,launch__occupancy_limit_shared_mem
declare -A BIN=( [original]=$HOME/cubff-orig/bin/main [luiz]=bin/main_r64_t256 [pedro]=bin/main_recomendado )
for v in original luiz pedro; do
  for sc in pre post; do
    args=(--max_epochs 128)
    [ "$sc" = post ] && args=(--load perf/ckpt/0000002048.dat --max_epochs 2176)
    CUDA_VISIBLE_DEVICES=0 ncu --csv --metrics $M -k regex:"MutateAndRun|CheckSelfRep" \
      ${BIN[$v]} --lang bff_noheads --num 104448 --seed 42 --print_interval 64 \
      --eval_selfrep --disable_output "${args[@]}" > "$OUT/${v}_${sc}.csv" 2> "$OUT/${v}_${sc}.err"
    echo "$v $sc rc=$? linhas=$(wc -l < $OUT/${v}_${sc}.csv)"
  done
done
