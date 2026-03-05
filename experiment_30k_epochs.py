#!/usr/bin/env python3
"""
Experimento: 100 simulações de 30k épocas cada
Verifica a existência de replicadores periodicamente durante a evolução
OTIMIZADO PARA CUDA/GPU
"""

import subprocess
import os
import csv
import json
from datetime import datetime
from pathlib import Path
import sys
import time

# Configurações do experimento
EXPERIMENT_CONFIG = {
    "num_runs": 50,  # 50 simulações (~10-12 horas na RTX 4060 Ti)
    "max_epochs": 30000,
    "lang": "bff_noheads",
    "num_programs": 104448,  # Mesmo que o run de 100k épocas bem-sucedido
    "mutation_prob": 262144,  # ~1/4096 per byte
    "print_interval": 5000,  # Estatísticas a cada 5000 épocas (como no run bem-sucedido)
    "checkpoint_interval": 5000,  # Salvar checkpoint a cada 5000 épocas
    "use_cuda": True,  # Usar CUDA para aceleração GPU
    "disable_output": False,  # Manter output para monitoramento (como no run bem-sucedido)
}

# Diretórios de saída
BASE_DIR = Path("experiments/30k_epochs_50runs")
LOGS_DIR = BASE_DIR / "logs"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

def setup_directories():
    """Cria estrutura de diretórios para o experimento"""
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    CHECKPOINTS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    print(f"✓ Diretórios criados em: {BASE_DIR}")

def check_cuda_available():
    """Verifica se CUDA está disponível"""
    try:
        # Tenta verificar se nvidia-smi está disponível
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            gpu_name = result.stdout.strip()
            print(f"✓ GPU detectada: {gpu_name}")
            return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        pass

    print("⚠ CUDA não detectado, usando versão CPU (mais lento)")
    return False

def save_config(cuda_available):
    """Salva configuração do experimento"""
    config_file = BASE_DIR / "config.json"
    config_data = {
        **EXPERIMENT_CONFIG,
        "timestamp": datetime.now().isoformat(),
        "base_dir": str(BASE_DIR),
        "cuda_available": cuda_available
    }
    with open(config_file, 'w') as f:
        json.dump(config_data, f, indent=2)
    print(f"✓ Configuração salva em: {config_file}")

def run_simulation(run_id, seed):
    """
    Executa uma simulação individual

    Args:
        run_id: ID da execução (0-99)
        seed: Semente aleatória para reprodutibilidade

    Returns:
        dict com resultados da simulação
    """
    log_file = LOGS_DIR / f"run_{run_id:03d}.csv"
    checkpoint_dir = CHECKPOINTS_DIR / f"run_{run_id:03d}"
    checkpoint_dir.mkdir(exist_ok=True)

    # Configuração de intervalos - seguindo o run bem-sucedido de 100k épocas
    print_interval = EXPERIMENT_CONFIG["print_interval"]
    clear_interval = print_interval  # Usar o mesmo valor (como no run bem-sucedido)

    # Comando para executar a simulação - EXATAMENTE como o run bem-sucedido
    cmd = [
        "./bin/main",
        "--lang", EXPERIMENT_CONFIG["lang"],
        "--num", str(EXPERIMENT_CONFIG["num_programs"]),
        "--max_epochs", str(EXPERIMENT_CONFIG["max_epochs"]),
        "--seed", str(seed),
        "--eval_selfrep",  # Avalia self-replication TODA época (computacionalmente caro, mas necessário)
        "--print_interval", str(print_interval),
        "--save_interval", str(EXPERIMENT_CONFIG["checkpoint_interval"]),
        "--clear_interval", str(clear_interval),
        "--checkpoint_dir", str(checkpoint_dir),
        "--log", str(log_file),
    ]

    # NÃO usar --disable_output para permitir monitoramento (como no run bem-sucedido)

    print(f"\n{'='*60}")
    print(f"Run {run_id + 1}/{EXPERIMENT_CONFIG['num_runs']} (seed={seed})")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        # Executa a simulação
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )

        elapsed_time = time.time() - start_time

        # Analisa o log gerado
        stats = analyze_log(log_file)

        # Calcula throughput
        if stats and stats.get("total_epochs", 0) > 0:
            epochs_per_second = stats["total_epochs"] / elapsed_time
            print(f"✓ Concluído em {elapsed_time:.1f}s ({epochs_per_second:.1f} épocas/s)")

        return {
            "run_id": run_id,
            "seed": seed,
            "success": True,
            "elapsed_time": elapsed_time,
            "stats": stats,
            "log_file": str(log_file),
            "checkpoint_dir": str(checkpoint_dir)
        }

    except subprocess.CalledProcessError as e:
        print(f"✗ Erro na execução {run_id}: {e}")
        print(f"  stdout: {e.stdout[:200]}")
        print(f"  stderr: {e.stderr[:200]}")
        return {
            "run_id": run_id,
            "seed": seed,
            "success": False,
            "error": str(e)
        }
    except Exception as e:
        print(f"✗ Erro inesperado na execução {run_id}: {e}")
        return {
            "run_id": run_id,
            "seed": seed,
            "success": False,
            "error": str(e)
        }

def analyze_log(log_file):
    """
    Analisa o arquivo de log de uma simulação

    Returns:
        dict com estatísticas agregadas
    """
    if not os.path.exists(log_file):
        return None

    stats = {
        "first_selfrep_epoch": None,
        "max_selfrep_count": 0,
        "final_brotli_bpb": None,
        "final_entropy": None,
        "total_epochs": 0,
    }

    try:
        with open(log_file, 'r') as f:
            reader = csv.DictReader(f)

            for row in reader:
                epoch = int(row.get('epoch', 0))
                stats["total_epochs"] = max(stats["total_epochs"], epoch)

                # Detecta primeiro replicador
                selfrep_count = int(row.get('selfrep_count', 0))
                if selfrep_count > 0 and stats["first_selfrep_epoch"] is None:
                    stats["first_selfrep_epoch"] = epoch

                # Rastreia máximo de replicadores
                stats["max_selfrep_count"] = max(stats["max_selfrep_count"], selfrep_count)

                # Estatísticas finais
                stats["final_brotli_bpb"] = float(row.get('brotli_bpb', 0))
                stats["final_entropy"] = float(row.get('h0', 0))

    except Exception as e:
        print(f"  Aviso: erro ao analisar log {log_file}: {e}")

    return stats

def save_aggregate_results(all_results):
    """
    Salva resultados agregados de todas as execuções
    """
    # Resultados individuais
    results_file = RESULTS_DIR / "all_runs.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Resultados individuais salvos em: {results_file}")

    # Estatísticas agregadas
    successful_runs = [r for r in all_results if r.get("success", False)]

    if not successful_runs:
        print("✗ Nenhuma execução bem-sucedida")
        return

    # Análise de replicadores
    runs_with_selfrep = [r for r in successful_runs
                         if r.get("stats", {}).get("first_selfrep_epoch") is not None]

    summary = {
        "total_runs": len(all_results),
        "successful_runs": len(successful_runs),
        "runs_with_selfrep": len(runs_with_selfrep),
        "selfrep_rate": len(runs_with_selfrep) / len(successful_runs) if successful_runs else 0,
    }

    if runs_with_selfrep:
        first_epochs = [r["stats"]["first_selfrep_epoch"] for r in runs_with_selfrep]
        max_counts = [r["stats"]["max_selfrep_count"] for r in runs_with_selfrep]

        summary["first_selfrep_epoch"] = {
            "min": min(first_epochs),
            "max": max(first_epochs),
            "mean": sum(first_epochs) / len(first_epochs),
            "median": sorted(first_epochs)[len(first_epochs) // 2]
        }

        summary["max_selfrep_count"] = {
            "min": min(max_counts),
            "max": max(max_counts),
            "mean": sum(max_counts) / len(max_counts),
            "median": sorted(max_counts)[len(max_counts) // 2]
        }

    # Salva resumo
    summary_file = RESULTS_DIR / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Resumo estatístico salvo em: {summary_file}")

    # Exibe resumo
    print("\n" + "="*60)
    print("RESUMO DO EXPERIMENTO")
    print("="*60)
    print(f"Total de execuções: {summary['total_runs']}")
    print(f"Execuções bem-sucedidas: {summary['successful_runs']}")
    print(f"Execuções com replicadores: {summary['runs_with_selfrep']}")
    print(f"Taxa de emergência de replicadores: {summary['selfrep_rate']:.1%}")

    if runs_with_selfrep:
        print(f"\nPrimeira época com replicadores:")
        print(f"  Mínimo: {summary['first_selfrep_epoch']['min']}")
        print(f"  Máximo: {summary['first_selfrep_epoch']['max']}")
        print(f"  Média: {summary['first_selfrep_epoch']['mean']:.1f}")
        print(f"  Mediana: {summary['first_selfrep_epoch']['median']}")

        print(f"\nMáximo de replicadores simultâneos:")
        print(f"  Mínimo: {summary['max_selfrep_count']['min']}")
        print(f"  Máximo: {summary['max_selfrep_count']['max']}")
        print(f"  Média: {summary['max_selfrep_count']['mean']:.1f}")
        print(f"  Mediana: {summary['max_selfrep_count']['median']}")

def main():
    """Execução principal do experimento"""
    print("="*60)
    print("EXPERIMENTO: 50 simulações de 30k épocas (CUDA OTIMIZADO)")
    print("="*60)
    print(f"Linguagem: {EXPERIMENT_CONFIG['lang']}")
    print(f"Programas: {EXPERIMENT_CONFIG['num_programs']}")
    print(f"Épocas por execução: {EXPERIMENT_CONFIG['max_epochs']}")
    print(f"Total de execuções: {EXPERIMENT_CONFIG['num_runs']}")
    print(f"Tempo estimado total: ~10-12 horas (RTX 4060 Ti)")
    print("="*60)

    # Verifica CUDA
    cuda_available = check_cuda_available()
    if EXPERIMENT_CONFIG.get("use_cuda", False) and not cuda_available:
        print("\n⚠ AVISO: CUDA solicitado mas não disponível.")
        print("  O experimento será executado na CPU (muito mais lento).")
        response = input("  Continuar? (s/n): ")
        if response.lower() != 's':
            print("Experimento cancelado.")
            sys.exit(0)

    # Setup
    setup_directories()
    save_config(cuda_available)

    # Verifica se o executável existe
    if not os.path.exists("./bin/main"):
        print("\n✗ Erro: ./bin/main não encontrado.")
        if cuda_available:
            print("  Execute: make")
        else:
            print("  Execute: make CUDA=0")
        sys.exit(1)

    # Executa todas as simulações
    all_results = []
    experiment_start_time = time.time()

    for run_id in range(EXPERIMENT_CONFIG["num_runs"]):
        # Usa run_id como base para a semente (para reprodutibilidade)
        seed = (1000 + run_id) % 128

        result = run_simulation(run_id, seed)
        all_results.append(result)

        # Calcula e exibe tempo estimado restante
        if run_id > 0:
            avg_time_per_run = (time.time() - experiment_start_time) / (run_id + 1)
            remaining_runs = EXPERIMENT_CONFIG["num_runs"] - (run_id + 1)
            estimated_remaining = avg_time_per_run * remaining_runs
            print(f"  Tempo médio por run: {avg_time_per_run:.1f}s")
            print(f"  Tempo estimado restante: {estimated_remaining/3600:.1f}h")

        # Salva resultados parciais a cada 10 execuções
        if (run_id + 1) % 10 == 0:
            partial_file = RESULTS_DIR / f"partial_{run_id + 1}.json"
            with open(partial_file, 'w') as f:
                json.dump(all_results, f, indent=2)
            print(f"✓ Resultados parciais salvos ({run_id + 1} execuções)")

    total_experiment_time = time.time() - experiment_start_time

    # Análise final
    save_aggregate_results(all_results)

    print("\n" + "="*60)
    print("EXPERIMENTO CONCLUÍDO!")
    print(f"Tempo total: {total_experiment_time/3600:.2f} horas")
    print(f"Tempo médio por run: {total_experiment_time/EXPERIMENT_CONFIG['num_runs']:.1f}s")
    print(f"Tempo médio por run: {total_experiment_time/EXPERIMENT_CONFIG['num_runs']/60:.1f} minutos")
    print(f"Resultados em: {BASE_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()
