#!/bin/bash
cd ~/cubff
for pair in "42 7" "1 2" "3 4" "5 6"; do
  set -- $pair
  CUDA_VISIBLE_DEVICES=0 ./bin/main --lang bff_noheads --num 104448 --seed $1 \
    --mutation_prob 0 --max_epochs 50000 --eval_selfrep --print_interval 256 \
    --disable_output --log logs/nomut_seed$1.csv > logs/nomut_seed$1.out 2>&1 &
  p1=$!
  CUDA_VISIBLE_DEVICES=1 ./bin/main --lang bff_noheads --num 104448 --seed $2 \
    --mutation_prob 0 --max_epochs 50000 --eval_selfrep --print_interval 256 \
    --disable_output --log logs/nomut_seed$2.csv > logs/nomut_seed$2.out 2>&1 &
  p2=$!
  wait $p1 $p2
  echo "lote $1/$2 concluido em $(date +%H:%M:%S)"
done
