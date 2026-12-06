#!/usr/bin/env python3
"""Le no stdin o CSV de `nsys stats --format csv` (nsys 2022.4: gpukernsum / gpumemtimesum)
e imprime um resumo curto. Tolera variacoes nos nomes de coluna entre versoes.
uso: ... | nsys_resumo.py kern | mem
"""
import csv, sys, re

mode = sys.argv[1] if len(sys.argv) > 1 else "kern"
lines = []
for l in sys.stdin:
    # o nsys imprime "Processing [x] with [y]... " sem quebra de linha, colado ao cabecalho
    if l.startswith("Processing") and "... " in l:
        l = l.split("... ")[-1]
    if l.strip() and not l.startswith(("Processing", "SKIPPED", "ERROR")):
        lines.append(l)
rows = list(csv.reader(lines))
if len(rows) < 2:
    print("  (vazio)"); sys.exit(0)

def norm(s): return re.sub(r"[^a-z%]", "", s.lower())
h = [norm(c) for c in rows[0]]
def col(d, *cands):
    for c in cands:
        if c in d: return d[c]
    raise KeyError(cands)

for r in rows[1:]:
    d = dict(zip(h, r))
    if mode == "kern":
        name = col(d, "name").split("<")[0].replace("void ", "").replace("(anonymous namespace)::", "")
        tot = float(col(d, "totaltimens", "totaltime")) / 1e6
        n = col(d, "instances", "count")
        avg = float(col(d, "avgns", "avg", "average")) / 1e6
        mx = float(col(d, "maxns", "max")) / 1e6
        print(f"  {name:22s} {float(col(d,'time%')):5.1f}%  total={tot:9.2f} ms  n={n:>4}  media={avg:8.3f} ms  max={mx:8.3f} ms")
    else:
        tot = float(col(d, "totaltimens", "totaltime")) / 1e6
        print(f"  {col(d,'operation'):28s} total={tot:8.2f} ms  n={col(d,'count','instances'):>5}")
