# CuBFF no TCC "Vida computacional em GPU" (INF/UFG, 2026)

Este ramo (`tcc-perf`) reúne o código, os scripts e os dados do trabalho de conclusão de
curso de Pedro Crispim Pereira, orientado pelo Prof. Wellington Santos Martins no
Instituto de Informática da UFG. Ele parte do *fork* de Almeida e Martins (ramo `main`
deste repositório), que por sua vez deriva do CuBFF original
(<https://github.com/paradigms-of-intelligence/cubff>).

## O que mudou em relação ao `main`

| Arquivo | Modificação |
|---|---|
| `Makefile` | `-arch sm_89` → `-arch sm_86`, para as RTX 3060 usadas no trabalho. |
| `Makefile.perf` | Variante do `Makefile` para a bancada: teto de registradores (`MAXRREG`), *threads* por bloco (`NUM_THREADS`), compilador `g++-12` (exigido pelo CUDA 12.0) e as opções abaixo. O `Makefile` original não é alterado. |
| `common_language.h` | Macros de compilação, todas com valor padrão que reproduz o comportamento do `main`: `CUBFF_NUM_THREADS` (tamanho do bloco), `CUBFF_SELFREP_SPLIT` (teste de autorreplicação em dois *kernels*: geração, com uma *thread* por programa × tentativa, e pontuação, com um bloco por programa e uma *thread* por posição da fita), `CUBFF_GEN_UNROLL1` e `CUBFF_MAIN_UNROLL1` (`#pragma unroll 1` em laços específicos). |

A configuração usada no TCC é a `recomendado`:

```bash
make -f Makefile.perf recomendado   # 40 registradores, 128 threads/bloco, dois kernels
./bin/main_recomendado --lang bff_noheads --num 104448 --seed 42 --eval_selfrep
```

## Bancada de desempenho

- `perf/bench.sh <binário> <tag>`: roda os quatro cenários da bancada (semente 42, 104.448
  programas, 1.024 épocas, com e sem avaliação, antes e depois da transição) e registra o
  tempo de parede e o MD5 do CSV de cada execução em `perf/results/results.csv`.
- `perf/bancada_3versoes.sh`: compara a versão original do Google, o *fork* de Almeida e
  Martins e a versão otimizada na mesma sessão (resultados com prefixo `g3_`).
- `perf/sweep.sh`, `perf/sweep2.sh`: varreduras de teto de registradores e tamanho de bloco.
- `perf/REGISTRO.md`: registro das medições e decisões, em ordem cronológica.
- `perf/results/`: resultados brutos (CSVs de cada execução, logs de compilação com
  registradores e *spills*).

O cenário "pós-transição" usa um *checkpoint* da época 2.048 da semente 42, que não está
no repositório por ser grande; ele é gerado com
`./bin/main_recomendado --lang bff_noheads --num 104448 --seed 42 --max_epochs 2048 --checkpoint_dir perf/ckpt --save_interval 2048`.

## Experimentos

- `perf/fila_experimentos.sh`: fila usada para as execuções científicas.
- `logs/run_seed*.csv`: regime com mutação (30.000 épocas, registro a cada 64).
- `logs/nomut_seed*.csv`: regime sem mutação (50.000 épocas, registro a cada 256;
  `--mutation_prob 0`).
- `logs/nomut_seed6_ckpt.csv`: nova execução da semente 6 sem mutação, até a época 18.000,
  com *checkpoints* a cada 256 épocas, usada no estudo da extinção.

## Verificações das três versões

- `perf/compara_ckpt.sh`: roda as três versões (original, Almeida e Martins, este
  trabalho) com `--eval_selfrep` e `--checkpoint_dir`, a partir da sopa aleatória
  (épocas 0 a 1.024) e do *checkpoint* pós-transição (épocas 2.048 a 3.072), e compara
  os *checkpoints* gravados a cada 256 épocas. Os nove *checkpoints* e os dois CSVs
  foram idênticos, byte a byte, nas três versões (`perf/results/compara_ckpt.log` e
  `perf/results/ckpt_cmp/md5.txt`). Os arquivos `.dat` não estão no repositório por
  serem grandes (cerca de 180 MB); o *script* os regenera.
- `perf/ocupacao_ncu.sh`: mede com o NVIDIA Nsight Compute a ocupação alcançada
  (`sm__warps_active.avg.pct_of_peak_sustained_active`) e a teórica
  (`sm__maximum_warps_per_active_cycle_pct`) dos *kernels* de simulação e de avaliação,
  em 128 épocas, nas mesmas duas sopas. Os CSVs brutos estão em `perf/results/ncu/`, e
  `py perf/resume_ncu.py perf/results/ncu` gera a tabela-resumo.
