#!/usr/bin/env python3
"""Fase 5 (micro-otimizacao): impede o desenrolar dos lacos de copia e de mutacao do
MutateAndRunPrograms, sob -DCUBFF_MAIN_UNROLL1=1. Motivacao: no CheckSelfRepGen o mesmo
pragma reduziu o spill de 1996 B para 8 B por thread; o kernel principal derrama 1008 B com
teto 64. Semantica identica (so muda a geracao de codigo). Aplicar depois de patch_fase2a.py
(ancoras independentes). Aborta se a ancora nao existir exatamente uma vez.
"""
PATH = "common_language.h"
src = open(PATH).read()

old = """  uint32_t p1 = shuf_idx[2 * index];
  uint32_t p2 = shuf_idx[2 * index + 1];
  for (size_t i = 0; i < kSingleTapeSize; i++) {
    tape[i] = programs[p1 * kSingleTapeSize + i];
    tape[i + kSingleTapeSize] = programs[p2 * kSingleTapeSize + i];
  }
  for (size_t i = 0; i < 2 * kSingleTapeSize; i++) {
    uint64_t rng =
        SplitMix64((num_programs * seed + index) * kSingleTapeSize * 2 + i);
    uint8_t repl = rng & 0xFF;
    uint64_t prob_rng = (rng >> 8) & ((1ULL << 30) - 1);
    if (prob_rng < mutation_prob) {
      tape[i] = repl;
    }
  }
  bool debug = false;
  size_t ops;
  if (index < num_indices) {
    ops = Language::Evaluate(tape, 8 * 1024, debug);
  } else {
    ops = 0;
  }
  for (size_t i = 0; i < kSingleTapeSize; i++) {
    programs[p1 * kSingleTapeSize + i] = tape[i];
    programs[p2 * kSingleTapeSize + i] = tape[i + kSingleTapeSize];
  }
"""
new = """  uint32_t p1 = shuf_idx[2 * index];
  uint32_t p2 = shuf_idx[2 * index + 1];
#if CUBFF_MAIN_UNROLL1
  // [perf/Fase 5] sem desenrolar: evita ~1 KB de spill por thread (ver REGISTRO.md)
#pragma unroll 1
#endif
  for (size_t i = 0; i < kSingleTapeSize; i++) {
    tape[i] = programs[p1 * kSingleTapeSize + i];
    tape[i + kSingleTapeSize] = programs[p2 * kSingleTapeSize + i];
  }
#if CUBFF_MAIN_UNROLL1
#pragma unroll 1
#endif
  for (size_t i = 0; i < 2 * kSingleTapeSize; i++) {
    uint64_t rng =
        SplitMix64((num_programs * seed + index) * kSingleTapeSize * 2 + i);
    uint8_t repl = rng & 0xFF;
    uint64_t prob_rng = (rng >> 8) & ((1ULL << 30) - 1);
    if (prob_rng < mutation_prob) {
      tape[i] = repl;
    }
  }
  bool debug = false;
  size_t ops;
  if (index < num_indices) {
    ops = Language::Evaluate(tape, 8 * 1024, debug);
  } else {
    ops = 0;
  }
#if CUBFF_MAIN_UNROLL1
#pragma unroll 1
#endif
  for (size_t i = 0; i < kSingleTapeSize; i++) {
    programs[p1 * kSingleTapeSize + i] = tape[i];
    programs[p2 * kSingleTapeSize + i] = tape[i + kSingleTapeSize];
  }
"""
assert src.count(old) == 1, "ancora do MutateAndRunPrograms nao encontrada"
open(PATH, "w").write(src.replace(old, new))
print("patch fase 5 (unroll) aplicado em", PATH)
