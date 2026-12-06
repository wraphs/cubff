#!/usr/bin/env bash
# Fila de experimentos do TCC no servidor do INF/UFG (dezembro/2026).
#
# 1. Bancada das três versões (Google x Luiz x Pedro), sozinha numa GPU.
# 2. Experimentos científicos com o binário otimizado (resultado byte a byte
#    idêntico ao herdado), um por GPU, em duas filas paralelas:
#    - semente 6 sem mutação com checkpoints (estudo da extinção);
#    - sementes 1-4 com mutação (30.000 épocas, registro a cada 64).
#
# Cada job só começa quando a GPU escolhida não tem nenhum processo de
# computação (servidor compartilhado).
#
# Uso: tmux new -d -s fila 'bash ~/cubff/fila/fila_experimentos.sh'
set -uo pipefail
cd ~/cubff
F=~/cubff/fila
mkdir -p "$F" logs ckpt_seed6
BIN=~/cubff-perf/bin/main_recomendado
LOG=$F/fila.log
JOBS=$F/jobs.txt

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

gpu_livre() { [ -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" ]; }
espera_gpu() { until gpu_livre "$1"; do sleep 300; done; }
qualquer_gpu() { while :; do for g in 0 1; do gpu_livre $g && { echo $g; return; }; done; sleep 300; done; }

# ---------------------------------------------------------------- fila de jobs
if [ ! -f "$JOBS" ]; then
  COMUM="--lang bff_noheads --num 104448 --eval_selfrep --disable_output"
  {
    echo "nomut_seed6_ckpt|$BIN $COMUM --seed 6 --mutation_prob 0 --max_epochs 18000 --print_interval 256 --checkpoint_dir ckpt_seed6 --save_interval 256 --log logs/nomut_seed6_ckpt.csv"
    for s in 1 2 3 4; do
      echo "run_seed$s|$BIN $COMUM --seed $s --mutation_prob 0.000244140625 --max_epochs 30000 --print_interval 64 --log logs/run_seed$s.csv"
    done
    # Sementes 8-23 sem mutação foram cortadas (dez/2026) por falta de janela de GPU.
  } > "$JOBS"
fi

proximo_job() {  # retira a primeira linha da fila, com trava
  flock "$JOBS.lock" bash -c "head -1 '$JOBS'; sed -i 1d '$JOBS'"
}

worker() {  # $1 = GPU
  local g=$1
  while :; do
    local job; job=$(proximo_job)
    [ -z "$job" ] && { log "GPU $g: fila vazia"; return; }
    local nome=${job%%|*} cmd=${job#*|}
    espera_gpu "$g"
    log "GPU $g: início $nome"
    local t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" > "logs/$nome.out" 2>&1
    log "GPU $g: fim $nome (status $?, $(( ($(date +%s)-t0)/60 )) min)"
  done
}

# ---------------------------------------------------------------- 1. bancada
if [ ! -f "$F/bancada.ok" ]; then
  log "aguardando GPU livre para a bancada"
  G=$(qualquer_gpu)
  log "bancada na GPU $G"
  cd ~/cubff-perf
  for r in 1 2; do
    perf/bench.sh ~/cubff-orig/bin/main  g3_original "$G" 1024 "$r" >> "$LOG" 2>&1
    perf/bench.sh bin/main_r64_t256      g3_luiz     "$G" 1024 "$r" >> "$LOG" 2>&1
    perf/bench.sh bin/main_recomendado   g3_pedro    "$G" 1024 "$r" >> "$LOG" 2>&1
  done
  cd ~/cubff
  touch "$F/bancada.ok"
  log "bancada concluída"
fi

# ---------------------------------------------------------------- 2. experimentos
worker 0 &
worker 1 &
wait
log "todos os jobs concluídos"
