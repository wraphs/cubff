#!/usr/bin/env python3
"""Fase 2a: divide CheckSelfRep em dois kernels (geracao + pontuacao), sem mudar o resultado.

Aplica-se SOMENTE a copia em ~/cubff-perf (branch perf). Cada substituicao exige que o
trecho original exista exatamente uma vez; caso contrario aborta sem escrever nada.

Ligado por -DCUBFF_SELFREP_SPLIT=1 (Makefile.perf: SELFREP_SPLIT=1). Sem a flag, o
caminho original do Google continua sendo usado, o que permite A/B no mesmo codigo.
"""
import sys

PATH = "common_language.h"
src = open(PATH).read()

# 1) Novos kernels, inseridos logo apos o CheckSelfRep original (que fica intacto e
#    continua servindo o caminho de depuracao --run/--debug em EvalParsedSelfrep).
anchor_kernels = """  result[index] = res[0] < res[1] ? res[0] : res[1];
}

template <typename Language>
void Simulation<Language>::RunSingleParsedProgram("""
new_kernels = """  result[index] = res[0] < res[1] ? res[0] : res[1];
}

// [perf/Fase 2a] CheckSelfRep em duas etapas. A etapa de geracao usa uma thread por
// par (programa, tentativa): mesma semente local, mesmo ruido, mesmas 5 geracoes do
// kernel original, mas a fita final vai para um rascunho em memoria global em vez de
// ficar em tapes[13][128] na pilha da thread. A etapa de pontuacao le as 13 fitas do
// rascunho e repete, comparacao por comparacao, o laco de contagem original.
// Layout do rascunho: scratch[(index * kNumIters + iter) * 128 + pos].
constexpr size_t kSelfrepIters = 13;
constexpr size_t kSelfrepExtraGens = 4;

template <typename Language>
__global__ void CheckSelfRepGen(const uint8_t *programs, size_t seed,
                                size_t num_programs, uint8_t *scratch) {
  size_t gid = GetIndex();
  size_t index = gid / kSelfrepIters;
  size_t i = gid % kSelfrepIters;
  if (index >= num_programs) return;
  uint64_t local_seed = SplitMix64(num_programs * seed + index);
  uint8_t noise[kSingleTapeSize];
  for (int j = 0; j < kSingleTapeSize; j++) {
    noise[j] =
        SplitMix64(local_seed ^ SplitMix64((i + 1) * kSingleTapeSize + j)) % 256;
  }
  uint8_t tape[2 * kSingleTapeSize] = {};
  for (int j = 0; j < kSingleTapeSize; j++) {
    tape[j] = programs[index * kSingleTapeSize + j];
    tape[j + kSingleTapeSize] = noise[j];
  }
#if CUBFF_GEN_UNROLL1
  // Variante u1: impede o desenrolar do laco das geracoes extras. Sem isto o ptxas
  // inclui o interpretador 5 vezes e derrama ~2 KB por thread (medido: 1996 B de
  // spill stores com teto 64). Semantica identica.
  Language::Evaluate(tape, 8 * 1024, false);
#pragma unroll 1
  for (size_t g = 0; g < kSelfrepExtraGens; g++) {
#pragma unroll 1
    for (int j = 0; j < kSingleTapeSize; j++) {
      tape[j] = tape[j + kSingleTapeSize];
      tape[j + kSingleTapeSize] = noise[j];
    }
    Language::Evaluate(tape, 8 * 1024, false);
  }
#else
  Language::Evaluate(tape, 8 * 1024, false);
  for (size_t g = 0; g < kSelfrepExtraGens; g++) {
    for (int j = 0; j < kSingleTapeSize; j++) {
      tape[j] = tape[j + kSingleTapeSize];
      tape[j + kSingleTapeSize] = noise[j];
    }
    Language::Evaluate(tape, 8 * 1024, false);
  }
#endif
  uint8_t *out = scratch + (index * kSelfrepIters + i) * 2 * kSingleTapeSize;
  for (int k = 0; k < 2 * kSingleTapeSize; k++) {
    out[k] = tape[k];
  }
}

// Pontuacao: a conta original e independente por posicao i, entao (na GPU) usamos um
// bloco de 128 threads por programa, thread = posicao. Threads vizinhas leem bytes
// vizinhos (coalescido) e a soma por metade e feita em memoria compartilhada. A
// primeira versao (uma thread por programa, leitura com passo de 1664 B) custava
// 167 ms por avaliacao no nsys; esta deve custar poucos ms. Na compilacao CPU (sem
// CUDA) fica a versao plana, equivalente.
template <typename Language>
__device__ __host__ inline bool SelfrepPosConsistent(const uint8_t *tapes, int i,
                                                     uint8_t prog_byte) {
  // tapes[a][i] em tapes[a * 128 + i]; replica exatamente o laco do CheckSelfRep original
  uint8_t v[kSelfrepIters];
  for (size_t a = 0; a < kSelfrepIters; a++) v[a] = tapes[a * 2 * kSingleTapeSize + i];
  for (size_t a = 0; a < kSelfrepIters; a++) {
    size_t count = 1;
    if (i < kSingleTapeSize && v[a] != prog_byte) continue;
    for (size_t b = a + 1; b < kSelfrepIters; b++) {
      if (v[a] == v[b]) count++;
    }
    if (count > kSelfrepIters / 4) return true;
  }
  return false;
}

#ifdef __CUDACC__
template <typename Language>
__global__ void CheckSelfRepScore(const uint8_t *programs, const uint8_t *scratch,
                                  size_t num_programs, size_t *result) {
  size_t index = blockIdx.x;
  int i = threadIdx.x;
  __shared__ int res[2];
  if (i < 2) res[i] = 0;
  __syncthreads();
  if (index < num_programs && i < 2 * kSingleTapeSize) {
    const uint8_t *tapes = scratch + index * kSelfrepIters * 2 * kSingleTapeSize;
    uint8_t prog_byte =
        i < kSingleTapeSize ? programs[index * kSingleTapeSize + i] : 0;
    if (SelfrepPosConsistent<Language>(tapes, i, prog_byte)) {
      atomicAdd(&res[i / kSingleTapeSize], 1);
    }
  }
  __syncthreads();
  if (i == 0 && index < num_programs) {
    result[index] = res[0] < res[1] ? (size_t)res[0] : (size_t)res[1];
  }
}
#else
template <typename Language>
void CheckSelfRepScore(const uint8_t *programs, const uint8_t *scratch,
                       size_t num_programs, size_t *result) {
  size_t index = GetIndex();
  if (index >= num_programs) return;
  const uint8_t *tapes = scratch + index * kSelfrepIters * 2 * kSingleTapeSize;
  size_t res[2] = {};
  for (int i = 0; i < 2 * kSingleTapeSize; ++i) {
    uint8_t prog_byte =
        i < kSingleTapeSize ? programs[index * kSingleTapeSize + i] : 0;
    if (SelfrepPosConsistent<Language>(tapes, i, prog_byte)) res[i / kSingleTapeSize]++;
  }
  result[index] = res[0] < res[1] ? res[0] : res[1];
}
#endif

template <typename Language>
void Simulation<Language>::RunSingleParsedProgram("""
assert src.count(anchor_kernels) == 1, "ancora dos kernels nao encontrada"
src = src.replace(anchor_kernels, new_kernels)

# 2) Alocacao unica do rascunho e do vetor de resultado (o original aloca/libera o
#    vetor de resultado a cada callback).
anchor_alloc = """  std::vector<uint8_t> brotlified_data(
      BrotliEncoderMaxCompressedSize(num_programs * kSingleTapeSize));
"""
new_alloc = """  std::vector<uint8_t> brotlified_data(
      BrotliEncoderMaxCompressedSize(num_programs * kSingleTapeSize));

#if CUBFF_SELFREP_SPLIT
  // [perf/Fase 2a] rascunho de num_programs x 13 x 128 bytes (174 MB para 104448
  // programas) e resultado, alocados uma vez.
  std::unique_ptr<DeviceMemory<uint8_t>> selfrep_scratch;
  std::unique_ptr<DeviceMemory<size_t>> selfrep_result;
  if (params.eval_selfrep) {
    selfrep_scratch.reset(new DeviceMemory<uint8_t>(
        num_programs * kSelfrepIters * 2 * kSingleTapeSize));
    selfrep_result.reset(new DeviceMemory<size_t>(num_programs));
  }
#endif
"""
assert src.count(anchor_alloc) == 1, "ancora da alocacao nao encontrada"
src = src.replace(anchor_alloc, new_alloc)

# 3) Chamada no callback: caminho novo sob a flag, caminho original preservado.
anchor_call = """      if (params.eval_selfrep) {
        DeviceMemory<size_t> result(num_programs);
        RUN(num_programs / kNumThreads, kNumThreads, CheckSelfRep<Language>,
            programs.Get(), seed(epoch), num_programs, result.Get(), false);
        Synchronize();
        result.Read(state.replication_per_prog.data(), num_programs);
      }
"""
new_call = """      if (params.eval_selfrep) {
#if CUBFF_SELFREP_SPLIT
        // [perf/Fase 2a] geracao (uma thread por programa x tentativa) + pontuacao.
        size_t gen_threads = num_programs * kSelfrepIters;
        RUN((gen_threads + kNumThreads - 1) / kNumThreads, kNumThreads,
            CheckSelfRepGen<Language>, programs.Get(), seed(epoch), num_programs,
            selfrep_scratch->Get());
#ifdef __CUDACC__
        // um bloco de 128 threads (uma por posicao) por programa
        RUN(num_programs, 2 * kSingleTapeSize, CheckSelfRepScore<Language>,
            programs.Get(), selfrep_scratch->Get(), num_programs,
            selfrep_result->Get());
#else
        RUN((num_programs + kNumThreads - 1) / kNumThreads, kNumThreads,
            CheckSelfRepScore<Language>, programs.Get(), selfrep_scratch->Get(),
            num_programs, selfrep_result->Get());
#endif
        Synchronize();
        selfrep_result->Read(state.replication_per_prog.data(), num_programs);
#else
        DeviceMemory<size_t> result(num_programs);
        RUN(num_programs / kNumThreads, kNumThreads, CheckSelfRep<Language>,
            programs.Get(), seed(epoch), num_programs, result.Get(), false);
        Synchronize();
        result.Read(state.replication_per_prog.data(), num_programs);
#endif
      }
"""
assert src.count(anchor_call) == 1, "ancora da chamada nao encontrada"
src = src.replace(anchor_call, new_call)

# 4) <memory> ja vem de common.h (std::unique_ptr); garantimos mesmo assim.
if "#include <memory>" not in src:
    src = src.replace("#include <functional>\n", "#include <functional>\n#include <memory>\n", 1)

open(PATH, "w").write(src)
print("patch fase 2a aplicado em", PATH)
