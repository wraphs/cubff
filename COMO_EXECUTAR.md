# Como Executar o Experimento - Guia Passo a Passo

## 🚀 Início Rápido (3 passos)

```bash
# 1. Compilar
make clean && make

# 2. Executar
python experiment_30k_epochs.py

# 3. Aguardar (~1 hora para teste atual com 5 runs × 5000 épocas)
```

---

## 📋 Passo a Passo Detalhado

### Passo 1: Verificar Pré-requisitos

```bash
# Verificar se a GPU está funcionando
nvidia-smi

# Deve mostrar algo como:
# NVIDIA GeForce RTX 4060 Ti
```

### Passo 2: Compilar o Projeto

```bash
# Limpar compilações anteriores e compilar com CUDA
make clean && make

# Verificar se o executável foi criado
ls -lh bin/main

# Deve mostrar um arquivo de ~14 MB
```

### Passo 3: (Opcional) Teste Rápido

O script já está configurado para um teste rápido:
- **5 simulações**
- **5.000 épocas** cada
- **Tempo estimado**: ~1 hora na RTX 4060 Ti

```bash
python experiment_30k_epochs.py
```

### Passo 4: Configurar para Experimento Completo

Após o teste funcionar, edite `experiment_30k_epochs.py`:

```python
EXPERIMENT_CONFIG = {
    "num_runs": 50,      # Altere de 5 para 50
    "max_epochs": 30000, # Altere de 5000 para 30000
    # ... resto mantém igual
}
```

### Passo 5: Executar Experimento Completo

```bash
python experiment_30k_epochs.py
```

**Tempo estimado**: ~10-12 horas na RTX 4060 Ti

---

## 📊 O Que Você Verá

### Início da Execução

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
```

### Durante a Execução

```
============================================================
Run 1/50 (seed=1000)
============================================================
✓ Concluído em 720.5s (41.6 épocas/s)
  Tempo médio por run: 720.5s
  Tempo estimado restante: 9.8h

============================================================
Run 2/50 (seed=1001)
============================================================
✓ Concluído em 715.2s (41.9 épocas/s)
  Tempo médio por run: 717.8s
  Tempo estimado restante: 9.6h
```

### Ao Final

```
============================================================
EXPERIMENTO CONCLUÍDO!
Tempo total: 10.23 horas
Tempo médio por run: 737.2s
Tempo médio por run: 12.3 minutos
Resultados em: experiments/30k_epochs_50runs
============================================================

RESUMO DO EXPERIMENTO
==========================================
Total de execuções: 50
Execuções bem-sucedidas: 50
Execuções com replicadores: 43
Taxa de emergência de replicadores: 86.0%

Primeira época com replicadores:
  Mínimo: 450
  Máximo: 15234
  Média: 3421.5
  Mediana: 2890
```

---

## 🔍 Monitoramento Durante a Execução

### Ver Uso da GPU (em outro terminal)

```bash
# Atualiza a cada 1 segundo
watch -n 1 nvidia-smi

# Ou para interface mais bonita (instale primeiro: sudo apt install nvtop)
nvtop
```

**O que observar**:
- **GPU Utilization**: Deve estar ~90-100%
- **Memory Usage**: ~1-2 GB
- **Temperature**: <80°C ideal, <90°C aceitável

### Ver Progresso do Experimento

```bash
# Ver últimas linhas do log de uma simulação
tail -f experiments/30k_epochs_50runs/logs/run_000.csv
```

---

## 📁 Onde Ficam os Resultados

Após a execução, você terá:

```
experiments/30k_epochs_50runs/
├── config.json              # Configuração usada
├── logs/
│   ├── run_000.csv         # Dados da simulação 0
│   ├── run_001.csv         # Dados da simulação 1
│   └── ...
├── checkpoints/
│   ├── run_000/
│   │   ├── epoch_5000.bin
│   │   ├── epoch_10000.bin
│   │   └── ...
│   └── ...
└── results/
    ├── all_runs.json       # Todos os resultados
    ├── summary.json        # Estatísticas agregadas
    ├── summary.csv         # Para Excel/R
    └── partial_*.json      # Salvos a cada 10 runs
```

---

## 🔧 Solução de Problemas

### Erro: "Unknown flag --callback_interval"

✅ **CORRIGIDO!** O script agora usa `--print_interval` (flag correta).

### Erro: "./bin/main not found"

```bash
# Compilar o projeto
make clean && make
```

### Erro: "CUDA not available"

```bash
# Verificar drivers
nvidia-smi

# Se não tiver GPU, compilar para CPU (muito mais lento)
make clean && make CUDA=0
```

### Simulação muito lenta

1. **Verificar se está usando GPU**:
   ```bash
   nvidia-smi  # Deve mostrar uso da GPU
   ```

2. **Verificar configuração**:
   - `disable_output: True` deve estar habilitado
   - `print_interval: 100` é o recomendado

### GPU com utilização baixa

```bash
# Verificar se o processo está rodando
ps aux | grep python

# Ver estatísticas
nvidia-smi dmon
```

---

## ⚡ Dicas para Acelerar

### 1. Reduzir Frequência de Verificação

```python
"print_interval": 500,        # Menos frequente (de 100 para 500)
"eval_selfrep_interval": 1000, # Menos frequente (de 500 para 1000)
```

**Ganho**: ~10-15% mais rápido

### 2. Desabilitar Checkpoints

```python
"checkpoint_interval": 999999,  # Nunca salva
```

**Ganho**: ~5-10% mais rápido
**Trade-off**: Não pode retomar se interromper

### 3. Executar em Background

```bash
# Rodar durante a noite
nohup python experiment_30k_epochs.py > experiment.log 2>&1 &

# Ver progresso
tail -f experiment.log

# Verificar se ainda está rodando
ps aux | grep python
```

### 4. Usar tmux (Recomendado!)

```bash
# Criar sessão
tmux new -s experiment

# Rodar experimento
python experiment_30k_epochs.py

# Detach (sair sem parar): Ctrl+B, depois D

# Reattach depois
tmux attach -t experiment
```

---

## 📈 Analisando os Resultados

Após o experimento terminar:

```bash
# Análise automática
python analyze_experiment.py experiments/30k_epochs_50runs
```

Ou explore manualmente:

```bash
# Ver resumo geral
cat experiments/30k_epochs_50runs/results/summary.json

# Ver log de uma simulação específica
cat experiments/30k_epochs_50runs/logs/run_025.csv

# Importar em Excel/LibreOffice
cat experiments/30k_epochs_50runs/results/summary.csv
```

---

## 🎓 Próximos Passos

1. ✅ **Teste rápido** (5 runs × 5000 épocas) - ~1 hora
2. ✅ **Verificar resultados** funcionam corretamente
3. ⏭️ **Configurar experimento completo** (50 runs × 30k épocas)
4. ⏭️ **Executar overnight** (~10-12 horas)
5. ⏭️ **Analisar resultados** e publicar!

---

## 📞 Precisa de Ajuda?

- 📖 Documentação completa: [EXPERIMENT_README.md](EXPERIMENT_README.md)
- ⚡ Guia CUDA: [QUICK_START_CUDA.md](QUICK_START_CUDA.md)
- 🔧 Otimizações GPU: [GPU_OPTIMIZATION_GUIDE.md](GPU_OPTIMIZATION_GUIDE.md)
- 📝 Projeto geral: [CLAUDE.md](CLAUDE.md)

---

**Boa sorte com o experimento! 🚀**
