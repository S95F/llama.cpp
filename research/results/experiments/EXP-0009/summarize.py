"""Summarize EXP-0009's decode runs: bench.jsonl (B2, llama-bench) and long.csv (1024 tokens, llama-completion).

    python research/results/experiments/EXP-0009/summarize.py

The warm-up runs (the first of each part) are listed but not counted.
"""
import csv
import json
import statistics as st
from pathlib import Path

DIR = Path(__file__).parent
A, B = "hybrid", "slru"


def blocks(rows, key):
    out = []
    for i in range(0, len(rows), 4):
        blk = rows[i:i + 4]
        a = st.mean(key(r) for r in blk if r["arm"] == A)
        b = st.mean(key(r) for r in blk if r["arm"] == B)
        out.append((''.join('A' if r["arm"] == A else 'B' for r in blk), a, b))
    return out


rows = [json.loads(l) for l in (DIR / "bench.jsonl").read_text().splitlines() if l.strip()]
rows.sort(key=lambda r: r["seq"])
print("B2 at 2048 MiB (-p 0 -n 64 -r 4), tok/s")
print("seq arm      build      mean_ts  reps")
for r in rows:
    reps = " ".join(f"{x:6.2f}" for x in r["samples_ts"])
    print(f"{r['seq']:>3} {r['arm']:<8} {r['build_commit']:<10} {r['avg_ts']:7.2f}  {reps}{'  (warm-up, not counted)' if r.get('warmup') else ''}")
rows = [r for r in rows if not r.get("warmup")]
for arm in (A, B):
    m = [r["avg_ts"] for r in rows if r["arm"] == arm]
    print(f"{arm:<8} runs {len(m)}  mean {st.mean(m):6.2f}  run sd {st.stdev(m):5.2f}  range {min(m):.2f} to {max(m):.2f}")
ds = []
for name, a, b in blocks(rows, lambda r: r["avg_ts"]):
    ds.append((a - b) / b * 100)
    print(f"block {name}: hybrid {a:6.2f}  slru {b:6.2f}  change {ds[-1]:+5.1f}%")
for k in range(len(rows[0]["samples_ts"])):
    a = st.mean(r["samples_ts"][k] for r in rows if r["arm"] == A)
    b = st.mean(r["samples_ts"][k] for r in rows if r["arm"] == B)
    print(f"rep {k + 1}: hybrid {a:6.2f}  slru {b:6.2f}  change {(a - b) / b * 100:+5.1f}%")
a = st.mean(r["avg_ts"] for r in rows if r["arm"] == A)
b = st.mean(r["avg_ts"] for r in rows if r["arm"] == B)
print(f"all: hybrid {a:6.2f}  slru {b:6.2f}  change {(a - b) / b * 100:+5.1f}%  (blocks {min(ds):+.1f}% to {max(ds):+.1f}%)")

print()
print("1024 tokens (llama-completion), eval ms per token; lower is faster")
lr = list(csv.DictReader(open(DIR / "long.csv")))
for mib in ("2048", "1024"):
    rs = [r for r in lr if r["mib"] == mib]
    print(f"-- {mib} MiB")
    for r in rs:
        warm = r["seq"].startswith("w")
        print(f"  {r['seq']:>4} {r['arm']:<7} {float(r['eval_ms_per_token']):7.2f} ms  {r['eval_tokens']:>5} tokens  hit {r['hit_rate']:>6}%"
              f"  uploaded {r['uploaded_mib']:>10} MiB  avail {r['avail_mib']:>6} MiB{'  (warm-up, not counted)' if warm else ''}")
    rs = [dict(r, eval=float(r["eval_ms_per_token"])) for r in rs if not r["seq"].startswith("w")]
    for arm in (A, B):
        m = [r["eval"] for r in rs if r["arm"] == arm]
        print(f"  {arm:<7} runs {len(m)}  mean {st.mean(m):7.2f} ms  run sd {st.stdev(m):5.2f}  range {min(m):.2f} to {max(m):.2f}")
    ds = []
    for name, a, b in blocks(rs, lambda r: r["eval"]):
        ds.append(a - b)
        print(f"  block {name}: hybrid {a:7.2f}  slru {b:7.2f}  change {a - b:+6.2f} ms ({(a - b) / b * 100:+5.1f}%)")
    a = st.mean(r["eval"] for r in rs if r["arm"] == A)
    b = st.mean(r["eval"] for r in rs if r["arm"] == B)
    print(f"  all: hybrid {a:7.2f}  slru {b:7.2f}  change {a - b:+6.2f} ms ({(a - b) / b * 100:+5.1f}%)  (blocks {min(ds):+.2f} to {max(ds):+.2f} ms)")
