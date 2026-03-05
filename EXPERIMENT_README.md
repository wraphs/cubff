# Experimento: 50 Simulações de 30k Épocas

Este documento descreve como executar e analisar o experimento de evolução de replicadores com 50 execuções independentes de 30.000 épocas cada.

## Objetivo

Investigar a emergência de programas auto-replicantes em diferentes condições iniciais, coletando estatísticas sobre:
- Taxa de emergência de replicadores
- Época da primeira emergência
- Número máximo de replicadores simultâneos
- Convergência de entropia e compressibilidade

**Configuração**: 50 simulações de 30.000 épocas cada
**Tempo estimado na RTX 4060 Ti**: ~10-12 horas

## Pré-requisitos

### IMPORTANTE: Use GPU/CUDA para performance máxima!

Este experimento é **ALTAMENTE RECOMENDADO** rodar com CUDA para aceleração por GPU. A diferença de performance é dramática:

- **GPU (CUDA)**: ~12-15 minutos por simulação de 30k épocas
- **CPU (OpenMP)**: ~2-4 horas por simulação

**Total para 50 execuções**:
- **GPU (RTX 4060 Ti)**: ~10-12 horas ⚡
- **CPU (16 threads)**: ~4-8 dias 🐌

### Setup

1. **Verificar GPU NVIDIA**:
   ```bash
   nvidia-smi  # Deve mostrar sua GPU
   ```

2. **Compilar com CUDA**:
   ```bash
   make  # Compila versão GPU (RECOMENDADO)
   ```

   Se não tiver GPU/CUDA:
   ```bash
   make CUDA=0  # Compila versão CPU (muito mais lento)
   ```

3. **Verificar Python**:
   ```bash
   python3 --version  # Python 3.6+
   ```

## Configuração do Experimento

O arquivo [experiment_30k_epochs.py](experiment_30k_epochs.py) contém as seguintes configurações:

```python
EXPERIMENT_CONFIG = {
    "num_runs": 50,               # 50 execuções independentes (~10-12h na RTX 4060 Ti)
    "max_epochs": 30000,          # 30k épocas por execução
    "lang": "bff_noheads",        # Linguagem BFF sem heads
    "num_programs": 131072,       # 128K programas no soup
    "mutation_prob": 262144,      # ~1/4096 por byte
    "eval_selfrep_interval": 500, # Verificar replicadores a cada 500 épocas
    "callback_interval": 100,     # Estatísticas a cada 100 épocas
    "checkpoint_interval": 5000,  # Checkpoint a cada 5000 épocas
    "use_cuda": True,             # ⚡ Usar CUDA/GPU (RECOMENDADO)
    "disable_output": True,       # Desabilitar output para mais velocidade
}
```

### Personalizando a Configuração

Para alterar parâmetros, edite o dicionário `EXPERIMENT_CONFIG` no arquivo:

- **`lang`**: Linguagem a usar (`bff_noheads`, `forth`, `subleq`, etc.)
- **`num_programs`**: Tamanho da população (deve ser suficiente para observar emergência)
- **`mutation_prob`**: Taxa de mutação (valores maiores = mais mutações)
- **`max_epochs`**: Duração de cada simulação
- **`eval_selfrep_interval`**: Frequência de verificação de replicadores (menor = mais preciso, mas mais lento)

## Executando o Experimento

### Execução Completa

```bash
# 1. Certifique-se de que compilou com CUDA
make

# 2. Execute o experimento
python3 experiment_30k_epochs.py
```

O script automaticamente:
- ✓ Detecta se CUDA/GPU está disponível
- ✓ Avisa se vai usar CPU (e pede confirmação)
- ✓ Cria diretório `experiments/30k_epochs_100runs/`
- ✓ Executa 100 simulações sequencialmente
- ✓ Mostra tempo estimado restante
- ✓ Salva logs individuais em `logs/`
- ✓ Salva checkpoints em `checkpoints/`
- ✓ Gera resultados agregados em `results/`

### Estrutura de Saída

```
experiments/30k_epochs_50runs/
├── config.json              # Configuração do experimento
├── logs/
│   ├── run_000.csv         # Log da simulação 0
│   ├── run_001.csv         # Log da simulação 1
│   ├── ...
│   └── run_049.csv         # Log da simulação 49
├── checkpoints/
│   ├── run_000/            # Checkpoints da simulação 0
│   │   ├── epoch_5000.bin
│   │   ├── epoch_10000.bin
│   │   └── ...
│   └── ...
└── results/
    ├── all_runs.json       # Resultados de todas as execuções
    ├── summary.json        # Estatísticas agregadas
    ├── summary.csv         # Resumo em CSV para análise
    ├── partial_10.json     # Resultados parciais (a cada 10 runs)
    ├── partial_20.json
    └── ...
```

### Teste Rápido

Para testar antes de rodar o experimento completo:

```python
"num_runs": 5,      # Apenas 5 execuções para teste (~1 hora)
"max_epochs": 5000, # Épocas reduzidas para teste rápido
```

Após confirmar que está funcionando, restaure os valores originais para o experimento completo.

## Analisando os Resultados

### Análise Básica

O script de experimento já gera um resumo ao final:

```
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

Nota: Com 50 simulações você ainda terá estatísticas robustas para análise!

### Análise Detalhada

Use o script de análise para insights adicionais:

```bash
python3 analyze_experiment.py experiments/30k_epochs_50runs
```

Isso gera:
- Análise de emergência por faixas de época
- Estatísticas de convergência (entropia, compressão)
- Arquivo CSV resumido para análise em Excel/R/etc.

### Análise de Logs Individuais

Para examinar uma execução específica:

```bash
# Ver log CSV
cat experiments/30k_epochs_50runs/logs/run_042.csv

# Verificar checkpoints
ls experiments/30k_epochs_50runs/checkpoints/run_042/
```

### Retomar Execução do Checkpoint

Para continuar uma simulação a partir de um checkpoint:

```bash
./bin/main \
  --load experiments/30k_epochs_50runs/checkpoints/run_042/epoch_10000.bin \
  --max_epochs 40000 \
  --log continued_run.csv
```

## Visualizando a Evolução

Para gerar visualizações de uma execução específica:

```bash
# Executar uma simulação com visualização 1D
./bin/main \
  --lang bff_noheads \
  --num 1024 \
  --max_epochs 5000 \
  --eval_selfrep \
  --draw_to visualization_1d/

# Converter PPM para GIF (requer ImageMagick)
convert -delay 10 visualization_1d/*.ppm evolution.gif
```

## Análise com Python Bindings

Se compilou com `PYTHON=1`, pode analisar os checkpoints diretamente:

```python
import cubff

# Carregar linguagem
lang = cubff.GetLanguage("bff_noheads")

# Analisar programa específico
program = b"[>+<-]" + b"\x00" * 58
score = lang.EvalSelfrep(program.decode('latin1'), epoch=0, seed=42)
print(f"Self-replication score: {score}")
```

## Dicas de Performance

### Acelerando o Experimento

1. **🚀 USE GPU/CUDA** (se disponível):
   ```bash
   make  # Compila com CUDA
   ```
   **Speedup: 10-50x vs CPU** - Esta é a otimização mais importante!

2. **Reduza frequência de verificação** (já otimizado no script):
   ```python
   "eval_selfrep_interval": 1000,  # Menos frequente = mais rápido
   "callback_interval": 500,
   "disable_output": True,          # Já configurado para velocidade máxima
   ```

3. **Desabilite checkpoints** (se não precisar retomar):
   ```python
   "checkpoint_interval": 999999,  # Nunca salva (ganha ~5-10% velocidade)
   ```

4. **Execute em paralelo** (múltiplas GPUs/máquinas):
   - Divida `num_runs` entre máquinas
   - Ajuste sementes para evitar duplicação
   - Combine resultados depois

   Exemplo para 4 GPUs:
   ```bash
   # GPU 0: runs 0-24
   python3 experiment_30k_epochs.py  # edite num_runs=25, seed base=1000

   # GPU 1: runs 25-49
   python3 experiment_30k_epochs.py  # edite num_runs=25, seed base=1025

   # GPU 2: runs 50-74
   python3 experiment_30k_epochs.py  # edite num_runs=25, seed base=1050

   # GPU 3: runs 75-99
   python3 experiment_30k_epochs.py  # edite num_runs=25, seed base=1075
   ```

### Estimando Tempo de Execução

**Tempo aproximado por simulação (30k épocas):**

| Hardware | Tempo/Simulação | Total 50 runs |
|----------|----------------|----------------|
| **RTX 4090** | ~8-10 min | ~7-9 horas ⚡ |
| **RTX 4060 Ti** | ~12-15 min | ~10-12 horas ⚡ |
| **RTX 3090** | ~10-15 min | ~9-13 horas ⚡ |
| **RTX 3060** | ~20-30 min | ~17-25 horas |
| **CPU 32 threads** | ~1-2 horas | ~2-4 dias 🐌 |
| **CPU 16 threads** | ~2-4 horas | ~4-8 dias 🐌 |
| **CPU 4 threads** | ~8-12 horas | ~16-25 dias 🐌 |

**O script mostra tempo estimado restante durante a execução!**

## Interpretando Resultados

### Taxa de Emergência

- **Alta (>80%)**: Parâmetros favorecem auto-replicação
- **Média (30-80%)**: Região crítica, interessante para estudo
- **Baixa (<30%)**: Condições desfavoráveis ou época insuficiente

### Época de Emergência

- **Precoce (<1000)**: Espaço de busca favorável
- **Tardia (>10000)**: Requer muita evolução
- **Nunca**: Aumentar épocas ou ajustar parâmetros

### Compressão (Brotli bpb)

- **~8.0**: Sopa aleatória (sem estrutura)
- **4.0-6.0**: Alguma estrutura emergente
- **2.0-4.0**: Forte estrutura/padrões (replicadores)
- **<2.0**: Dominação de poucos padrões

## Solução de Problemas

### Erro: `./bin/main not found`

Compile o projeto:
```bash
make CUDA=0
```

### Erro: `Permission denied`

Torne os scripts executáveis:
```bash
chmod +x experiment_30k_epochs.py analyze_experiment.py
```

### Simulações muito lentas

- Verifique se está usando versão GPU (`make` sem `CUDA=0`)
- Reduza `num_programs` (ex: 65536 ou 32768)
- Aumente `eval_selfrep_interval` (ex: 1000)

### Memória insuficiente

Reduza:
```python
"num_programs": 65536,  # Metade do default
```

### Nenhum replicador encontrado

Tente:
- Aumentar `max_epochs` (ex: 50000)
- Ajustar `mutation_prob` (testar valores maiores/menores)
- Usar linguagem diferente (ex: `bff` em vez de `bff_noheads`)

## Experimentos Adicionais

### Comparar Linguagens

Execute experimentos paralelos com diferentes linguagens:

```bash
# Editar experiment_30k_epochs.py
"lang": "bff_noheads"    # Experimento 1
"lang": "forth"          # Experimento 2
"lang": "bff_selfmove"   # Experimento 3
```

### Varrer Taxas de Mutação

```python
for mutation_exp in range(16, 22):
    EXPERIMENT_CONFIG["mutation_prob"] = 1 << mutation_exp
    # Executar experimento
```

### Estudar Dinâmicas Temporais

Usar checkpoints para analisar evolução:

```python
# Carregar checkpoints em diferentes épocas
# Calcular métricas de diversidade
# Rastrear ancestralidade de replicadores
```

## Referências

- Paper original: ["Computational Life"](https://arxiv.org/abs/2406.19108)
- Documentação do projeto: [CLAUDE.md](CLAUDE.md)
- Scripts Python: `python/` directory

## Contato

Para dúvidas ou sugestões sobre este experimento, abra uma issue no repositório.
