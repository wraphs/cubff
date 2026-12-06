#!/usr/bin/env bash
# Bancada Original (Google) x Fork do Luiz x Otimizada (Pedro), no servidor do INF/UFG.
#
# Reaproveita perf/bench.sh do ramo `perf` (mesmos 4 cenários do capítulo 3.6:
# semente 42, 104.448 programas, 1.024 épocas, print_interval 64).
# Espera uma GPU ficar ociosa (sem processos de computação) antes de começar,
# para não disputar a placa com outros usuários nem contaminar os tempos.
#
# Binários:
#   original  ~/cubff-orig/bin/main       f212e84, só -arch sm_75 -> sm_86
#                                         (32 thr/bloco, sem -maxrregcount, sem fast_math)
#   luiz      bin/main_r64_t256           configuração herdada (64 reg., 256 thr.)
#   pedro     bin/main_recomendado        ramo perf (40 reg., 128 thr., selfrep em 2 kernels)
#
# Uso (no servidor):  tmux new -d -s bancada3 'bash ~/cubff-perf/perf/bancada_3versoes.sh'
# Resultado: linhas com tag g3_* em ~/cubff-perf/perf/results/results.csv
set -euo pipefail
cd ~/cubff-perf
REP=${REP:-2}
LOG=perf/results/bancada3.log

gpu_livre() {  # imprime o índice de uma GPU sem processos de computação
  for g in 0 1; do
    if [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; then
      echo "$g"; return 0
    fi
  done
  return 1
}

echo "$(date -Is) aguardando GPU livre" | tee -a "$LOG"
until GPU=$(gpu_livre); do sleep 300; done
echo "$(date -Is) usando GPU $GPU" | tee -a "$LOG"

for r in $(seq 1 "$REP"); do
  for v in original luiz pedro; do
    case $v in
      original) BIN=~/cubff-orig/bin/main ;;
      luiz)     BIN=bin/main_r64_t256 ;;
      pedro)    BIN=bin/main_recomendado ;;
    esac
    perf/bench.sh "$BIN" "g3_$v" "$GPU" 1024 "$r" 2>&1 | tee -a "$LOG"
  done
done
echo "$(date -Is) fim" | tee -a "$LOG"
