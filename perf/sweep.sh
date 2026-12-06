#!/bin/bash
# perf/sweep.sh - Fase 1: compila e mede as combinacoes de -maxrregcount x threads por bloco.
# Nenhuma mudanca de algoritmo: todos os CSVs devem ter o MESMO md5 do baseline.
# uso: perf/sweep.sh [gpu=0] [epocas=1024]
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-0}; EPOCHS=${2:-1024}
LOG=perf/results/sweep.log
echo "=== sweep inicio $(date -Is) gpu=$GPU epocas=$EPOCHS ===" | tee -a "$LOG"

for r in 64 96 128 ""; do
  for t in 128 256 512; do
    tag="r${r:-none}_t${t}"
    echo "--- build $tag $(date -Is)" | tee -a "$LOG"
    make -f Makefile.perf MAXRREG="$r" NUM_THREADS="$t" TAG="$tag" PTXAS_V=1 \
      > "perf/results/build_${tag}.log" 2>&1
    echo "--- bench $tag $(date -Is)" | tee -a "$LOG"
    perf/bench.sh "bin/main_${tag}" "$tag" "$GPU" "$EPOCHS" 1 | tee -a "$LOG"
  done
done

# baseline repetido para medir o ruido da bancada
for rep in 2 3; do
  perf/bench.sh bin/main_r64_t256 r64_t256 "$GPU" "$EPOCHS" "$rep" | tee -a "$LOG"
done
echo "=== sweep fim $(date -Is) ===" | tee -a "$LOG"
