#!/bin/bash
# perf/profile.sh - perfil por kernel com o nsys do servidor (pacote sem importador no PATH:
# usamos /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter na mao).
# Cenario: 128 epocas a partir do checkpoint 2048 (pos-transicao) com eval a cada 64 (3 avaliacoes).
# uso: perf/profile.sh <binario> <tag> [gpu=1]
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=$1; TAG=$2; GPU=${3:-1}
IMP=/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter
OUT=perf/results/nsys_$TAG
rm -f "$OUT".qdstrm "$OUT".nsys-rep "$OUT".qdrep
CUDA_VISIBLE_DEVICES=$GPU nsys profile -o "$OUT" --force-overwrite true "$BIN" \
  --lang bff_noheads --num 104448 --seed 42 --load perf/ckpt/0000002048.dat \
  --max_epochs 2176 --print_interval 64 --eval_selfrep --disable_output --log /dev/null \
  > "$OUT".log 2>&1 || true
if [ -f "$OUT".qdstrm ]; then "$IMP" -i "$OUT".qdstrm >> "$OUT".log 2>&1 || true; fi
REP=""
for f in "$OUT".nsys-rep "$OUT".qdrep; do [ -f "$f" ] && REP=$f && break; done
[ -n "$REP" ] || { echo "sem relatorio; veja $OUT.log"; exit 1; }
rm -f "$OUT".qdstrm   # 12 MB cada e o disco esta em 98%
echo "=== $TAG: kernels (128 epocas pos-transicao, 3 avaliacoes) ==="
nsys stats --report gpukernsum --format csv "$REP" 2>/dev/null | grep -vE '^$|^SKIPPED|^Processing' | python3 perf/nsys_resumo.py kern
nsys stats --report gpumemtimesum --format csv "$REP" 2>/dev/null | grep -vE '^$|^SKIPPED|^Processing' | python3 perf/nsys_resumo.py mem
