"""Resume un CSV de e3_atencion.py: media y CV por (L, modo, backend), y razón contra math."""
import csv
import statistics
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
groups = defaultdict(list)
for r in rows:
    groups[(int(r["seq"]), r["mode"], r["backend"])].append(r)

print(f"P_idle: {float(rows[0]['p_idle_start']):.2f} W al inicio, {float(rows[0]['p_idle_end']):.2f} W al final\n")
print(f"{'L':>5} {'modo':8} {'backend':10} {'GFLOP':>8} {'MiB':>6} {'ms':>8} {'J':>8} {'CV':>6} "
      f"{'J din':>8} {'CV din':>6} {'J din/GFLOP':>11} {'vs math':>8} {'vs manual':>9}")
for (seq, mode, backend), rs in sorted(groups.items()):
    j = [float(r["joules"]) for r in rs]
    d = [float(r["dynamic_joules"]) for r in rs]
    s = statistics.mean(float(r["seconds"]) for r in rs)
    gflop = int(rs[0]["flops"]) / 1e9
    def ratio(base):
        b = groups.get((seq, mode, base))
        return statistics.mean(d) / statistics.mean(float(r["dynamic_joules"]) for r in b) if b else float("nan")
    cv = lambda x: statistics.stdev(x) / statistics.mean(x) if len(x) > 1 else 0.0
    print(f"{seq:>5} {mode:8} {backend:10} {gflop:>8.1f} {int(rs[0]['peak_bytes']) / 2**20:>6.0f} "
          f"{s * 1e3:>8.2f} {statistics.mean(j):>8.3f} {cv(j):>6.1%} {statistics.mean(d):>8.3f} "
          f"{cv(d):>6.1%} {statistics.mean(d) / gflop:>11.4f} {ratio('math'):>8.2f} {ratio('manual'):>9.2f}")
