# Guia Rápido: Experimento com CUDA

## TL;DR - Começar AGORA

```bash
# 1. Verificar GPU
nvidia-smi

# 2. Compilar com CUDA
make clean && make

# 3. Rodar experimento
python3 experiment_30k_epochs.py
```

**Tempo esperado com RTX 4060 Ti**: ~10-12 horas para 50 simulações de 30k épocas ⚡

---

## Checklist Completo

### ☐ Pré-requisitos

- [ ] GPU NVIDIA instalada e funcionando
- [ ] Drivers NVIDIA atualizados
- [ ] CUDA Toolkit instalado (10.0+)
- [ ] Python 3.6+ instalado

### ☐ Compilação

```bash
# Limpar builds anteriores
make clean

# Compilar versão CUDA (GPU)
make

# Verificar compilação bem-sucedida
ls -lh bin/main
```

**Dica**: Se der erro de compilação, verifique se CUDA Toolkit está no PATH:
```bash
nvcc --version  # Deve mostrar versão do CUDA
```

### ☐ Teste Rápido

Antes de rodar o experimento completo, teste com uma simulação curta:

```bash
./bin/main --lang bff_noheads --num 4096 --max_epochs 100 --eval_selfrep
```

**Esperado**:
- Deve completar em ~5-10 segundos
- Mostra MOps/s (milhões de operações por segundo)
- GPU: ~100-500 MOps/s
- CPU: ~5-20 MOps/s

### ☐ Configurar Experimento

Edite [experiment_30k_epochs.py](experiment_30k_epochs.py) se necessário:

```python
EXPERIMENT_CONFIG = {
    "num_runs": 50,            # 50 simulações (~10-12h)
    "max_epochs": 30000,       # Reduza para teste: 1000
    "use_cuda": True,          # Mantenha True
    "disable_output": True,    # Mantenha True para velocidade
}
```

**Para teste inicial**: Use `num_runs: 5` e `max_epochs: 5000` (~1 hora)

### ☐ Executar

```bash
python3 experiment_30k_epochs.py
```

**O que você verá**:
```
============================================================
EXPERIMENTO: 50 simulações de 30k épocas (CUDA OTIMIZADO)
============================================================
Linguagem: bff_noheads
Programas: 131072
Épocas por execução: 30000
Total de execuções: 50
Tempo estimado total: ~10-12 horas (RTX 4060 Ti)
============================================================
✓ GPU detectada: NVIDIA GeForce RTX 4060 Ti
✓ Diretórios criados em: experiments/30k_epochs_50runs
✓ Configuração salva em: experiments/30k_epochs_50runs/config.json

============================================================
Run 1/50 (seed=1000)
============================================================
✓ Concluído em 720.5s (41.6 épocas/s)
  Tempo médio por run: 720.5s
  Tempo estimado restante: 9.8h
```

### ☐ Monitorar GPU (opcional)

Em outro terminal:

```bash
# Monitorar uso de GPU em tempo real
watch -n 1 nvidia-smi

# Ou usar ferramenta mais detalhada
nvtop  # Instale: sudo apt install nvtop
```

**O que procurar**:
- **GPU Utilization**: Deve estar ~80-100% durante simulação
- **Memory Usage**: ~1-2 GB para config padrão
- **Temperature**: <80°C é ideal, <90°C é aceitável

---

## Otimizações Avançadas

### 1. Múltiplas GPUs em Paralelo

Se você tem múltiplas GPUs, execute simultaneamente:

```bash
# Terminal 1 (GPU 0)
CUDA_VISIBLE_DEVICES=0 python3 experiment_gpu0.py &

# Terminal 2 (GPU 1)
CUDA_VISIBLE_DEVICES=1 python3 experiment_gpu1.py &
```

**Configure cada script com diferentes runs** (se tiver 2 GPUs):
- `experiment_gpu0.py`: `num_runs: 25`, seed base 1000 (runs 0-24)
- `experiment_gpu1.py`: `num_runs: 25`, seed base 1025 (runs 25-49)

Isso reduz o tempo total para ~5-6 horas!

### 2. Execução em Background com nohup

Para rodar durante a noite ou em servidor remoto:

```bash
nohup python3 experiment_30k_epochs.py > experiment.log 2>&1 &

# Monitorar progresso
tail -f experiment.log

# Verificar se ainda está rodando
ps aux | grep python3
```

### 3. Usar tmux/screen para Sessões Persistentes

```bash
# Iniciar sessão tmux
tmux new -s experiment

# Rodar experimento
python3 experiment_30k_epochs.py

# Detach: Ctrl+B, depois D
# Reattach depois: tmux attach -t experiment
```

---

## Troubleshooting

### Erro: "CUDA not available"

```bash
# Verificar drivers
nvidia-smi

# Verificar CUDA
nvcc --version

# Se não tiver CUDA, compilar para CPU
make clean && make CUDA=0
```

### Erro: "Out of memory"

Reduza o tamanho da população:

```python
"num_programs": 65536,  # Metade do default (128K → 64K)
```

### GPU não está sendo usada (Utilization 0%)

```bash
# Verificar se compilou com CUDA
ldd bin/main | grep cuda

# Deve mostrar linhas como:
#   libcudart.so.11.0 => /usr/local/cuda/lib64/libcudart.so.11.0

# Se não mostrar, recompile:
make clean && make
```

### Simulação muito lenta mesmo com GPU

1. **Verifique callback_interval**: Valores muito baixos deixam lento
   ```python
   "callback_interval": 100,  # OK
   "callback_interval": 10,   # Muito frequente, deixa lento
   ```

2. **Verifique eval_selfrep_interval**: Avaliação é custosa
   ```python
   "eval_selfrep_interval": 500,   # OK
   "eval_selfrep_interval": 100,   # Muito frequente, 5x mais lento
   ```

3. **Desabilite checkpoints para teste**:
   ```python
   "checkpoint_interval": 999999,  # Nunca salva
   ```

---

## Estimativas de Tempo por GPU

Baseado em 30k épocas, 128K programas, `eval_selfrep_interval=500`:

| GPU | TDP | Tempo/Run | 50 Runs | 5 Runs (teste) |
|-----|-----|-----------|---------|----------------|
| **RTX 4090** | 450W | ~10 min | ~8-9 horas | ~50 min |
| **RTX 4080** | 320W | ~12 min | ~10 horas | ~60 min |
| **RTX 4060 Ti** | 160W | ~13 min | ~11 horas | ~65 min |
| **RTX 3090** | 350W | ~12 min | ~10 horas | ~60 min |
| **RTX 3080** | 320W | ~15 min | ~12-13 horas | ~75 min |
| **RTX 3070** | 220W | ~18 min | ~15 horas | ~90 min |
| **RTX 3060** | 170W | ~25 min | ~21 horas | ~125 min |
| **RTX 2080 Ti** | 250W | ~20 min | ~17 horas | ~100 min |

**Dica**: Execute primeiro com `num_runs=5` e `max_epochs=5000` para estimar (~1 hora)!

---

## Próximos Passos

Após o experimento terminar:

1. **Analisar resultados**:
   ```bash
   python3 analyze_experiment.py experiments/30k_epochs_50runs
   ```

2. **Visualizar dados**:
   ```bash
   # CSV para análise em Excel/R/Python
   cat experiments/30k_epochs_50runs/results/summary.csv
   ```

3. **Explorar logs individuais**:
   ```bash
   # Ver log de uma simulação específica
   cat experiments/30k_epochs_50runs/logs/run_025.csv
   ```

4. **Criar visualizações** (opcional):
   - Importe CSVs no Excel/LibreOffice
   - Use Python/R para gráficos
   - Scripts em `python/` para análises avançadas

---

## Dúvidas?

- Leia o [EXPERIMENT_README.md](EXPERIMENT_README.md) completo
- Consulte o [CLAUDE.md](CLAUDE.md) para detalhes técnicos
- Abra uma issue no GitHub
