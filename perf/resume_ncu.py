import csv, sys, io, re, statistics as st
from pathlib import Path
from collections import defaultdict
D = Path(sys.argv[1])
def num(v):
    return float(v.replace(".", "").replace(",", ".")) if re.search(r",\d", v) else float(v.replace(",", ""))
print(f"{'versao':9}{'cen':5}{'kernel':22}{'n':>4}{'alcanc%':>9}{'teor%':>7}{'reg':>5}{'bloco':>6}{'grade':>8}{'t_ms':>9}  limites(reg/blk/warps/smem)")
for v in ["original", "luiz", "pedro"]:
    for sc in ["pre", "post"]:
        txt = (D / f"{v}_{sc}.csv").read_text(encoding="utf-8", errors="replace")
        txt = txt[txt.index('"ID"'):]
        k = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(io.StringIO(txt)):
            nome = re.search(r"(MutateAndRunPrograms|CheckSelfRep\w*)", r["Kernel Name"]).group(1)
            k[nome][r["Metric Name"]].append(num(r["Metric Value"]))
        for nome, m in k.items():
            g = lambda key: m.get(key, [float("nan")])
            ach = g("sm__warps_active.avg.pct_of_peak_sustained_active")
            print(f"{v:9}{sc:5}{nome:22}{len(ach):>4}{st.mean(ach):>9.1f}{st.mean(g('sm__maximum_warps_per_active_cycle_pct')):>7.1f}"
                  f"{st.mean(g('launch__registers_per_thread')):>5.0f}{st.mean(g('launch__block_size')):>6.0f}{st.mean(g('launch__grid_size')):>8.0f}"
                  f"{st.mean(g('gpu__time_duration.sum'))/1e6 if st.mean(g('gpu__time_duration.sum'))>1e5 else st.mean(g('gpu__time_duration.sum')):>9.3f}  "
                  f"{st.mean(g('launch__occupancy_limit_registers')):.0f}/{st.mean(g('launch__occupancy_limit_blocks')):.0f}/{st.mean(g('launch__occupancy_limit_warps')):.0f}/{st.mean(g('launch__occupancy_limit_shared_mem')):.0f}"
                  f"   alc min-max {min(ach):.1f}-{max(ach):.1f}")
