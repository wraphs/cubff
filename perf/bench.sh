#!/bin/bash
# perf/bench.sh - bancada de medicao: roda um binario em ate 4 cenarios e registra
# tempo de parede, s/epoca e o md5 do CSV (prova de que o resultado nao mudou).
#
# Cenarios (semente 42, 104448 programas, print_interval 64):
#   pre_noeval   sopa aleatoria, sem avaliacao de auto-replicacao
#   pre_eval     sopa aleatoria, com --eval_selfrep
#   post_noeval  a partir do checkpoint da epoca 2048 (sopa dominada por replicadores)
#   post_eval    idem, com --eval_selfrep
# Os cenarios "post" so rodam se perf/ckpt/0000002048.dat existir.
#
# uso: perf/bench.sh <binario> <tag> [gpu=0] [epocas=1024] [rep=1]
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=$1; TAG=$2; GPU=${3:-0}; EPOCHS=${4:-1024}; REP=${5:-1}
CKPT=perf/ckpt/0000002048.dat
OUT=perf/results/raw; mkdir -p "$OUT"
RES=perf/results/results.csv
[ -f "$RES" ] || echo "timestamp,tag,rep,scenario,gpu,epochs,wall_s,s_per_epoch,csv_md5,csv_lines" > "$RES"

run() { # <cenario> <args...>
  local sc=$1; shift
  local csv="$OUT/${TAG}_${sc}_rep${REP}.csv"
  local t0 t1 wall spe
  t0=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES=$GPU "$BIN" --lang bff_noheads --num 104448 --seed 42 \
    --print_interval 64 --disable_output --log "$csv" "$@" \
    > "$OUT/${TAG}_${sc}_rep${REP}.out" 2>&1
  t1=$(date +%s.%N)
  wall=$(awk "BEGIN{printf \"%.3f\", $t1-$t0}")
  spe=$(awk "BEGIN{printf \"%.6f\", ($t1-$t0)/$EPOCHS}")
  echo "$(date -Is),$TAG,$REP,$sc,$GPU,$EPOCHS,$wall,$spe,$(md5sum < "$csv" | cut -d' ' -f1),$(wc -l < "$csv")" | tee -a "$RES"
}

run pre_noeval --max_epochs "$EPOCHS"
run pre_eval   --max_epochs "$EPOCHS" --eval_selfrep
if [ -f "$CKPT" ]; then
  run post_noeval --load "$CKPT" --max_epochs $((2048 + EPOCHS))
  run post_eval   --load "$CKPT" --max_epochs $((2048 + EPOCHS)) --eval_selfrep
fi
