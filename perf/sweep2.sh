#!/bin/bash
# perf/sweep2.sh - Fase 1b: tetos de registradores ABAIXO de 64. Motivacao: na varredura 1,
# subir o teto para 96 piorou 24% (ocupacao caiu de 1024 para 640 threads/SM); logo a
# ocupacao pesa mais que os spills nesta GPU, e vale testar 40 (1536 threads/SM, 100%),
# 48 (1280) e 56 (1152). 32 entra como extremo.
# uso: perf/sweep2.sh [gpu=0] [epocas=1024]
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-0}; EPOCHS=${2:-1024}
LOG=perf/results/sweep.log
echo "=== sweep2 inicio $(date -Is) gpu=$GPU epocas=$EPOCHS ===" | tee -a "$LOG"

for r in 56 48 40 32; do
  for t in 128 256; do
    tag="r${r}_t${t}"
    echo "--- build $tag $(date -Is)" | tee -a "$LOG"
    make -f Makefile.perf MAXRREG="$r" NUM_THREADS="$t" TAG="$tag" PTXAS_V=1 \
      > "perf/results/build_${tag}.log" 2>&1
    echo "--- bench $tag $(date -Is)" | tee -a "$LOG"
    perf/bench.sh "bin/main_${tag}" "$tag" "$GPU" "$EPOCHS" 1 | tee -a "$LOG"
  done
done
echo "=== sweep2 fim $(date -Is) ===" | tee -a "$LOG"
