#!/usr/bin/env python3
"""
Script de análise para os resultados do experimento de 30k épocas
Gera gráficos e estatísticas detalhadas
"""

import json
import csv
from pathlib import Path
import sys

def load_results(base_dir):
    """Carrega resultados do experimento"""
    results_file = Path(base_dir) / "results" / "all_runs.json"

    if not results_file.exists():
        print(f"✗ Arquivo de resultados não encontrado: {results_file}")
        sys.exit(1)

    with open(results_file, 'r') as f:
        return json.load(f)

def analyze_emergence_timeline(results, base_dir):
    """
    Analisa a linha do tempo de emergência de replicadores
    ao longo das épocas
    """
    logs_dir = Path(base_dir) / "logs"

    # Dicionário: época -> número de runs com replicadores
    emergence_timeline = {}

    for result in results:
        if not result.get("success", False):
            continue

        log_file = logs_dir / f"run_{result['run_id']:03d}.csv"
        if not log_file.exists():
            continue

        try:
            with open(log_file, 'r') as f:
                reader = csv.DictReader(f)

                has_selfrep = False
                for row in reader:
                    epoch = int(row.get('epoch', 0))
                    selfrep_count = int(row.get('selfrep_count', 0))

                    if selfrep_count > 0 and not has_selfrep:
                        # Primeira época com replicadores neste run
                        emergence_timeline[epoch] = emergence_timeline.get(epoch, 0) + 1
                        has_selfrep = True

        except Exception as e:
            print(f"  Aviso: erro ao processar {log_file}: {e}")

    return emergence_timeline

def analyze_convergence(results, base_dir):
    """
    Analisa a convergência das simulações em termos de
    entropia e compressão
    """
    logs_dir = Path(base_dir) / "logs"

    convergence_data = {
        "brotli_bpb": [],
        "entropy": [],
        "higher_entropy": []
    }

    for result in results:
        if not result.get("success", False):
            continue

        log_file = logs_dir / f"run_{result['run_id']:03d}.csv"
        if not log_file.exists():
            continue

        try:
            with open(log_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

                if rows:
                    # Pega estatísticas finais
                    last_row = rows[-1]
                    convergence_data["brotli_bpb"].append(float(last_row.get('brotli_bpb', 0)))
                    convergence_data["entropy"].append(float(last_row.get('h0', 0)))
                    convergence_data["higher_entropy"].append(float(last_row.get('higher_entropy', 0)))

        except Exception as e:
            print(f"  Aviso: erro ao processar {log_file}: {e}")

    return convergence_data

def print_emergence_analysis(emergence_timeline):
    """Exibe análise de emergência"""
    print("\n" + "="*60)
    print("ANÁLISE DE EMERGÊNCIA DE REPLICADORES")
    print("="*60)

    if not emergence_timeline:
        print("Nenhum replicador emergiu nas simulações.")
        return

    epochs = sorted(emergence_timeline.keys())

    print(f"Primeira emergência: época {epochs[0]}")
    print(f"Última emergência: época {epochs[-1]}")
    print(f"Total de runs com emergência: {sum(emergence_timeline.values())}")

    # Distribuição por faixas de época
    ranges = [
        (0, 1000, "0-1k"),
        (1000, 5000, "1k-5k"),
        (5000, 10000, "5k-10k"),
        (10000, 20000, "10k-20k"),
        (20000, 30000, "20k-30k")
    ]

    print("\nDistribuição por faixa de época:")
    for start, end, label in ranges:
        count = sum(emergence_timeline.get(e, 0) for e in range(start, end))
        if count > 0:
            print(f"  {label}: {count} runs")

def print_convergence_analysis(convergence_data):
    """Exibe análise de convergência"""
    print("\n" + "="*60)
    print("ANÁLISE DE CONVERGÊNCIA")
    print("="*60)

    for metric, values in convergence_data.items():
        if not values:
            continue

        values_sorted = sorted(values)
        n = len(values)

        print(f"\n{metric.upper()}:")
        print(f"  Mínimo: {min(values):.4f}")
        print(f"  Máximo: {max(values):.4f}")
        print(f"  Média: {sum(values)/n:.4f}")
        print(f"  Mediana: {values_sorted[n//2]:.4f}")
        print(f"  Q1 (25%): {values_sorted[n//4]:.4f}")
        print(f"  Q3 (75%): {values_sorted[3*n//4]:.4f}")

def export_csv_summary(results, base_dir, emergence_timeline):
    """Exporta resumo em CSV para análise externa"""
    output_file = Path(base_dir) / "results" / "summary.csv"

    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)

        # Cabeçalho
        writer.writerow([
            "run_id", "seed", "success",
            "first_selfrep_epoch", "max_selfrep_count",
            "final_brotli_bpb", "final_entropy", "total_epochs"
        ])

        # Dados
        for result in results:
            stats = result.get("stats", {})
            writer.writerow([
                result.get("run_id", ""),
                result.get("seed", ""),
                result.get("success", False),
                stats.get("first_selfrep_epoch", ""),
                stats.get("max_selfrep_count", ""),
                stats.get("final_brotli_bpb", ""),
                stats.get("final_entropy", ""),
                stats.get("total_epochs", "")
            ])

    print(f"\n✓ Resumo CSV exportado para: {output_file}")

def main():
    """Execução principal da análise"""
    if len(sys.argv) < 2:
        print("Uso: python analyze_experiment.py <diretório_do_experimento>")
        print("Exemplo: python analyze_experiment.py experiments/30k_epochs_100runs")
        sys.exit(1)

    base_dir = sys.argv[1]

    print("="*60)
    print("ANÁLISE DO EXPERIMENTO")
    print("="*60)
    print(f"Diretório: {base_dir}")

    # Carrega resultados
    results = load_results(base_dir)
    print(f"✓ {len(results)} execuções carregadas")

    # Análises
    emergence_timeline = analyze_emergence_timeline(results, base_dir)
    convergence_data = analyze_convergence(results, base_dir)

    # Exibe resultados
    print_emergence_analysis(emergence_timeline)
    print_convergence_analysis(convergence_data)

    # Exporta CSV
    export_csv_summary(results, base_dir, emergence_timeline)

    print("\n" + "="*60)
    print("ANÁLISE CONCLUÍDA!")
    print("="*60)

if __name__ == "__main__":
    main()
