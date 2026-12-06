#!/usr/bin/env python3
"""Resume perf/results/results.csv: s/epoca por (tag, cenario), ganho sobre o baseline
r64_t256 e checagem de que todo cenario tem UM unico md5 (resultado inalterado).

uso: perf/resumo.py [results.csv] [--epochs 1024]
"""
import csv, sys
from collections import defaultdict

path = "perf/results/results.csv"
epochs = "1024"
args = sys.argv[1:]
if args and not args[0].startswith("--"):
    path = args.pop(0)
if "--epochs" in args:
    epochs = args[args.index("--epochs") + 1]

rows = [r for r in csv.DictReader(open(path)) if r["epochs"] == epochs]
by = defaultdict(list)      # (tag, scenario) -> [s_per_epoch]
md5 = defaultdict(set)      # scenario -> {md5}
for r in rows:
    by[(r["tag"], r["scenario"])].append(float(r["s_per_epoch"]))
    md5[r["scenario"]].add(r["csv_md5"])

scen = ["pre_noeval", "pre_eval", "post_noeval", "post_eval"]
tags = sorted({t for t, _ in by}, key=lambda t: (t != "r64_t256", t))
base = {s: min(by.get(("r64_t256", s), [float("nan")])) for s in scen}

print(f"epocas={epochs}  (s/epoca em ms; entre parenteses, ganho vs r64_t256; menor = melhor)")
print(f"{'tag':<18}" + "".join(f"{s:>22}" for s in scen))
for t in tags:
    line = f"{t:<18}"
    for s in scen:
        v = by.get((t, s))
        if not v:
            line += f"{'-':>22}"
            continue
        m = min(v)
        rep = f"x{len(v)}" if len(v) > 1 else ""
        line += f"{m*1000:>12.2f} ({base[s]/m:5.3f}){rep:>3}"
    print(line)

print()
for s in scen:
    ok = len(md5[s]) == 1
    print(f"md5 {s:<12}: {'UNICO' if ok else 'DIVERGENTE'} {sorted(md5[s])}")

# custo por avaliacao de auto-replicacao (16 avaliacoes em 1024 epocas com print_interval 64)
n_eval = int(epochs) // 64
print()
print("custo por avaliacao de auto-replicacao (s):")
for t in tags:
    for pre, post in (("pre_noeval", "pre_eval"), ("post_noeval", "post_eval")):
        a, b = by.get((t, pre)), by.get((t, post))
        if a and b:
            c = (min(b) - min(a)) * int(epochs) / n_eval
            print(f"  {t:<18} {post:<10} {c:6.2f}")
