#!/bin/bash
# Compara os checkpoints (sopa inteira) das três versões nos cenários da bancada.
set -uo pipefail
cd ~/cubff-perf
OUT=perf/results/ckpt_cmp; rm -rf "$OUT"; mkdir -p "$OUT"
declare -A BIN=( [original]=$HOME/cubff-orig/bin/main [luiz]=bin/main_r64_t256 [pedro]=bin/main_recomendado )
for v in original luiz pedro; do
  for sc in pre post; do
    d="$OUT/$v/$sc"; mkdir -p "$d"
    extra=(--max_epochs 1024)
    [ "$sc" = post ] && extra=(--load perf/ckpt/0000002048.dat --max_epochs 3072)
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=0 "${BIN[$v]}" --lang bff_noheads --num 104448 --seed 42 \
      --print_interval 64 --eval_selfrep --disable_output --log "$d/log.csv" \
      --checkpoint_dir "$d" --save_interval 256 "${extra[@]}" > "$d/out.txt" 2>&1
    echo "$v $sc rc=$? $(( $(date +%s)-t0 ))s $(ls $d/*.dat 2>/dev/null | wc -l) ckpts"
  done
done
echo "--- md5 por arquivo (sopa + metadados):"
for sc in pre post; do
  for f in $(ls $OUT/pedro/$sc/*.dat | xargs -n1 basename); do
    echo "$sc $f $(for v in original luiz pedro; do md5sum < $OUT/$v/$sc/$f | cut -c1-8; done | tr "\n" " ")"
  done
  echo "$sc log.csv $(for v in original luiz pedro; do md5sum < $OUT/$v/$sc/log.csv | cut -c1-8; done | tr "\n" " ")"
done
