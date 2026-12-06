# Registro da bancada de desempenho (branch `perf`)

Objetivo: medir e, depois, reduzir o tempo por época do CuBFF nas RTX 3060 do
servidor do INF/UFG **sem alterar o resultado da simulação**. Toda mudança é feita em
cópias (esta branch/worktree), nunca no `~/cubff` original (branch `main`).

## Resultado até aqui (30/09/2026)

Configuração recomendada (`make -f Makefile.perf recomendado` → `bin/main_recomendado`):
teto de **40 registradores**, **128 threads por bloco**, **CheckSelfRep em dois kernels**
(geração com uma thread por programa × tentativa, pontuação com um bloco por programa) e
laço das gerações extras **sem desenrolar**. Nenhuma mudança de semântica: o CSV da simulação
é **byte a byte idêntico** ao do binário original (md5 único em cada um dos 4 cenários, em
todas as ~40 execuções da bancada).

| cenário (1024 épocas, semente 42, 104448 programas) | original (Luiz, r64_t256) | recomendado | ganho |
|---|---|---|---|
| sopa aleatória, sem eval | 16,87 ms/época | 16,00 | 1,05× |
| sopa aleatória, com eval a cada 64 | 46,66 | 27,01 | 1,73× |
| pós-transição, sem eval | 13,95 | 13,21 | 1,06× |
| pós-transição, com eval a cada 64 | 46,30 | 25,35 | 1,83× |
| custo de uma avaliação de auto-replicação (pós-transição) | 2,07 s | 0,78 s | 2,7× |

Para a campanha típica (`--eval_selfrep --print_interval 64`) o tempo cai ~45%; com
`--print_interval 256` o ganho é menor, porque a avaliação pesa menos.

**Descobertas que mudam o plano original:** a época em si é barata nos dois regimes; o
"3,8× pós-transição" do diário é o custo da avaliação (0,9 s → 2 s assim que há replicadores).
Nesta GPU a ocupação vale mais que os spills: subir o teto de registradores piora até 33%,
e zerar o spill do kernel da época (`MAIN_UNROLL1`) não altera o tempo. Blocos de 512 perdem.

**Próximas frentes (não executadas):** Fase 3, Brotli e cópia em paralelo com a GPU
(~1,8 ms/época, ~10% do tempo sem eval); Fase 4, fila de pares para balancear warps; Fase 5,
interpretador (tabela de opcodes em memória constante, varredura de colchetes); Fase 6, dois
processos por GPU. Decisão pendente do Pedro: adotar `recomendado` nas próximas campanhas.

## Regras

1. `~/cubff` (branch `main`) não é tocado. O trabalho vive em `~/cubff-perf`
   (git worktree da branch `perf`). `git diff main..perf` mostra tudo que mudou.
2. Toda mudança de código é registrada aqui com data, motivo e resultado, e
   commitada na branch `perf`.
3. Prova de equivalência: para a mesma semente, o CSV (`epoch, brotli_size,
   soup_size, higher_entropy, number_selfreps`) tem de sair **byte a byte igual**
   ao do binário original. O md5 fica em `perf/results/results.csv`.
4. Linhagem: Google (`paradigms-of-intelligence/cubff`, até f212e84) →
   Luiz (a7022eb..2396d7d) → Pedro (40ca753..). A branch `perf` parte de f552194.

## Arquivos desta bancada

- `Makefile.perf` — variante do Makefile do Luiz com `MAXRREG`, `NUM_THREADS`,
  `PTXAS_V`, `TAG`, `ONLY_LANG`. O `Makefile` original não muda.
- `common_language.h` — edições, todas atrás de macros com padrão = comportamento do Luiz:
  `kNumThreads` via `-DCUBFF_NUM_THREADS`; kernels `CheckSelfRepGen`/`CheckSelfRepScore` e
  chamada sob `CUBFF_SELFREP_SPLIT`; `#pragma unroll 1` sob `CUBFF_GEN_UNROLL1` e `CUBFF_MAIN_UNROLL1`.
  O `CheckSelfRep` original permanece intacto (usado por `--run --debug`).
- `perf/bench.sh` — mede um binário em 4 cenários (pré/pós-transição × com/sem
  eval) e grava tempo + md5 do CSV.
- `perf/sweep.sh` — Fase 1: varre `-maxrregcount` ∈ {64, 96, 128, sem} ×
  threads/bloco ∈ {128, 256, 512}.
- `perf/sweep2.sh` — Fase 1b: tetos 56/48/40/32 × threads/bloco 128/256.
- `perf/patch_fase2a.py` — Fase 2a: CheckSelfRep em dois kernels (flags `SELFREP_SPLIT`, `GEN_UNROLL1`).
- `perf/patch_fase5_unroll.py` — `MAIN_UNROLL1`: laços do kernel da época sem desenrolar (medido: sem ganho).
- `perf/profile.sh` + `perf/nsys_resumo.py` — perfil por kernel com o nsys (importador chamado à mão).
- `perf/resumo.py` — tabela de ganhos + checagem de md5 único por cenário.
- `perf/results/copia_2a/` — medições feitas na cópia temporária `~/cubff-perf-2a` (removida em 30/09).
- `perf/results/` — `results.csv` (medições), `raw/` (CSVs e saídas), logs de build.
- `perf/ckpt/` — checkpoint da época 2048 da semente 42 (regime pós-transição).

## Fatos medidos antes de qualquer mudança (23/09/2026)

- `cuobjdump --dump-resource-usage build/bff_noheads.o` no binário original:
  - `MutateAndRunPrograms`: REG 64 (no teto), STACK 736 B
  - `CheckSelfRep`: REG 64 (no teto), STACK 2160 B
- RTX 3060: 28 SMs, 1536 threads/SM, 65536 registradores/SM, 128 KB L1/SM.
  Com 64 registradores/thread: 1024 threads/SM (67%), 4 blocos de 256 por SM,
  112 blocos residentes. Grade principal: 204 blocos = 1,82 ondas.
- Diário 09/09: ~17 ms/época pré-transição, ~65 ms pós (3,8×); 0,89 s por
  avaliação de auto-replicação.

## Linha do tempo

### 2026-09-30

- 18:02 Servidor: as duas GPUs livres (0%, 1 MiB), disco 98% (25 GB livres),
  `~/cubff` limpo em f552194. `nsys`, `ncu`, `tmux` disponíveis.
- Criado worktree `~/cubff-perf` (branch `perf`). Patch de `kNumThreads` em
  `common_language.h` (só parametriza; valor padrão inalterado).
- 18:05 Baseline `bin/main_r64_t256` compilado com `Makefile.perf` (g++-12, 19 s).
  `-Xptxas -v`: MutateAndRunPrograms 64 reg, 736 B de pilha, **1008 B spill stores /
  1192 B spill loads**; CheckSelfRep 64 reg, 2160 B de pilha, 532 B / 1268 B de spill.
  Ou seja, com o teto de 64 o kernel principal derrama ~1 KB por thread por passagem.
- 18:07 Geração do checkpoint pós-transição (GPU 1): semente 42, mutação padrão,
  2048 épocas, `--save_interval 256`, saída em `perf/ckpt/`.
- 18:07 Equivalência original × cópia (GPU 0, 256 épocas): ver `perf/results/results.csv`
  (tags `orig` e `r64_t256`).
- 18:06 Equivalência confirmada: `orig` (binário de `~/cubff`) e `r64_t256` produzem CSV com
  md5 idêntico em 256 épocas, sem eval (d4818d92…) e com eval (79235997…). Bancada validada.
- 18:07 Checkpoint gerado: `perf/ckpt/0000002048.dat` (semente 42, mutação padrão). Na época 2049
  a sopa comprime para 2,68 MB (aleatória: 6,68 MB) e o teste estrito conta 4068 replicadores
  (pico de ~12,4 mil na época 641). Regime pós-transição confirmado pelo brotli; a queda da
  contagem estrita com mutação fica anotada para investigar depois (não afeta a bancada).
- 18:08 Fase 1 lançada em `tmux` (sessão `sweep`, GPU 0, 1024 épocas por cenário):
  12 configurações × 4 cenários + baseline repetido 2× para medir ruído. Commit 6ae1049.
- 18:20 Varredura 1 interrompida após a r96_t256 (a r96_t512 foi cortada com só o pre_noeval,
  28,3 ms). Motivo: subir o teto de registradores piora em todos os cenários (96/128: 21,0 ms;
  96/256: 25,1 ms; 96/512: 28,3 ms, contra 16,9 ms do baseline) porque a ocupação cai de 1024
  para 640/512 threads por SM e o kernel continua derramando (534 B com 96 registradores).
  Configurações 128 e "sem teto" só reduziriam mais a ocupação; não foram medidas.
  Conclusão parcial: nesta GPU a ocupação pesa mais que os spills. Blocos de 512 são ~6% piores
  que 256; 128 empata com 256 (16,4 × 16,9 ms).
  (Nota operacional: um `pkill -f` com o nome do binário derrubou a própria sessão ssh; a
  varredura 2 foi lançada em seguida, às 18:22.)
- 18:22 Varredura 2 (`perf/sweep2.sh`): tetos 56, 48, 40 (100% de ocupação) e 32, com 128 e 256
  threads por bloco; depois baseline repetido 2× para medir o ruído.
- 18:24 Fase 2a testada em cópia temporária `~/cubff-perf-2a` (rsync da branch, sem .git) para não
  interferir na varredura 2, que recompila o `common_language.h` da branch. Patch aplicado por
  `perf/patch_fase2a.py`, build `SELFREP_SPLIT=1` (tag r64_t256_split). ptxas: CheckSelfRepGen
  64 reg, 1104 B pilha, 1996 B spill stores / 2000 B loads; CheckSelfRepScore 33 reg, 0 spill.
  Bench na GPU 1 (sessão tmux `f2a`): baseline e split, 1024 épocas, 4 cenários, resultados em
  `~/cubff-perf-2a/perf/results/results.csv` (copiar para a branch ao final).
- 18:29 **Fase 2a (A/B na GPU 1, 1024 épocas, cópia temporária):** md5 idênticos ao original nos 4
  cenários. ms/época: pre_eval 47,1 → 36,2; post_eval 47,0 → 34,7; sem eval inalterado (17,2/14,1).
  Custo por avaliação: 1,91 → 1,23 s (aleatória) e 2,11 → 1,32 s (pós-transição), ganho 1,55–1,6×.
  Tempo total com print_interval 64: −23%. Abaixo do esperado (2–5×); suspeita: 2 KB de spill por
  thread no CheckSelfRepGen. Dados em `perf/results/results_f2a_gpu1.csv`.
- 18:33 Perfil nsys (128 épocas pós-transição, GPU 1; `perf/profile.sh`, importador chamado à mão
  porque o pacote do nsys não o expõe; `ncu` bloqueado por permissão de contadores):
  original: CheckSelfRep 2077 ms/avaliação (72,6%), MutateAndRunPrograms 12,2 ms/época (27,4%).
  split v1: CheckSelfRepGen 1144 ms + CheckSelfRepScore 167 ms. A pontuação estava lendo 1664 B
  por thread com passo de 1664 B (sem coalescência). Época: 12,2 ms de GPU × 14,0 ms de parede →
  ~1,8 ms/época de host (Brotli do callback amortizado), alvo da Fase 3.
- 18:40 **Fase 2a v2:** pontuação reescrita como um bloco de 128 threads por programa (thread =
  posição, redução em memória compartilhada); função `SelfrepPosConsistent` replica o laço
  original por posição. ptxas: 25 registradores, 0 B de pilha. Builds na cópia temporária:
  r64_t256_split, r48_t128_split, r40_t128_split (bench na GPU 1, sessão tmux `f2b`).
  Resultados v1 preservados em `results_v1.csv` da cópia.
- 18:44 **Spill resolvido por `#pragma unroll 1`.** ptxas com teto 64: CheckSelfRepGen passa de
  1996 B de spill stores para **8 B** (pilha 1104 → 208 B) só impedindo o desenrolar do laço das
  4 gerações extras (variante `GEN_UNROLL1=1`, sufixo `_u1`). Aplicando o mesmo aos laços de
  cópia e mutação do MutateAndRunPrograms (`MAIN_UNROLL1=1`, sufixo `_m1`, patch
  `perf/patch_fase5_unroll.py`): 1008 B → **0 B** de spill, pilha 736 → 128 B, em 64, 48 e 40
  registradores. Ou seja, o kernel inteiro cabe em 40 registradores sem derramar (100% de
  ocupação possível). Nenhuma mudança de semântica. Benches enfileirados: `_u1` na GPU 0
  (sessão `q0`, após a varredura 2) e `_u1_m1` na GPU 1 (sessão `q1`, após o f2b).
- 18:42 **Fase 2a v2 medida (GPU 1, 1024 épocas, md5 idênticos nos 4 cenários):** ms/época em
  post_eval: original 47,0 → split v2 r64_t256 32,4 → r48_t128 27,8 → r40_t128 26,5 (−44%).
  Custo por avaliação pós-transição: 2,11 → 1,17 / 0,94 / 0,87 s (2,4×). pre_eval: 46,7 → 28,3.
  Sem eval o teto menor rende ~9% (14,0 → 12,8 ms). Dados: `perf/results/results_2a_gpu1.csv`.
- 18:45 **Fase 1 concluída** (`python3 perf/resumo.py`; baseline r64_t256 repetido 3×, variação ~1%;
  md5 único nos 4 cenários para as 14 configurações). Ganho sobre o baseline, ms/época:

  | config | pre_noeval | pre_eval | post_noeval | post_eval |
  |---|---|---|---|---|
  | r64_t256 (Luiz) | 16,87 | 46,66 | 13,95 | 46,30 |
  | r40_t128 | 15,80 (+7%) | 37,14 (+26%) | 12,68 (+10%) | 36,69 (+26%) |
  | r32_t128 | 15,72 (+7%) | 37,54 (+24%) | 12,66 (+10%) | 36,77 (+26%) |
  | r48_t128 | 15,78 (+7%) | 39,11 (+19%) | 12,98 (+8%) | 38,51 (+20%) |
  | r96_t256 | 25,06 (−33%) | 66,76 (−30%) | 19,74 (−29%) | 66,10 (−30%) |

  Leitura: nesta GPU a ocupação manda. Teto 40 dá 1536 threads/SM (100%) e o kernel, mesmo
  derramando mais, rende mais. Blocos de 128 sempre ≥ 256 ≥ 512. O CheckSelfRep original
  responde ainda melhor ao teto baixo (2,07 → 1,54 s por avaliação). Vencedora: **r40_t128**.
- 18:49 Filas encerradas. u1/m1 com teto 40: r40_t128_split_u1 = 15,6 / 26,8 / 12,7 / 25,0 ms;
  r40_t128_split_u1_m1 = 16,2 / 27,5 / 13,1 / 25,8. `u1` ajuda a avaliação (~5%); `m1` não ajuda
  (ligeiramente pior) → fica fora da configuração recomendada, mas o patch permanece para reprodução.
- 18:51 Promoção para a branch: patches 2a e 5 aplicados em `common_language.h` (+162 linhas, tudo
  atrás de macros), alvo `recomendado` no `Makefile.perf` (todas as linguagens, 2m21s de build).
  Compilação CPU (`make CUDA=0`) do bff_noheads continua passando.
- 18:53 **Validação final na GPU 0 (`bin/main_recomendado`):** md5 idênticos; 16,00 / 27,01 / 13,21 /
  25,35 ms/época. Cópia temporária `~/cubff-perf-2a` removida (artefatos em `perf/results/copia_2a/`).
