"""EXP-0013: the arms against the references with EXP-0011's tables, then the hypotheses on matched undisturbed requests.

    python compare.py ref_a counts_a prof_a ref_b counts_b deploy ref_c prof_b counts_c ref_d > compare.txt

An arm is judged on the requests during which codey-gui stayed off the GPU in the arm and in at least one reference
(every request, if the window was closed and left no log). B is the mean of the ref launches.
"""
import importlib.util
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
# EXP-0011's script has the same file name, so it is loaded by path
spec = importlib.util.spec_from_file_location("compare_exp0011", HERE.parent / "EXP-0011" / "compare.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

base.DIR = HERE
base.CAP = Path("C:/nsys/exp0013")
MIN_MATCHED = 33
KEYS = ("ref", "counts", "prof", "deploy")


def quiet(a):
    return a["quiet"] if a["quiet"] is not None else {r["i"] for r in a["recs"]}


def matched(a, refs):
    """Requests compared, read time and generation time per token against the references, in percent."""
    rows = []
    for r in a["recs"][1:]:
        if r["i"] not in quiet(a):
            continue
        b = [x["recs"][r["i"]]["timings"] for x in refs if x is not a and r["i"] in quiet(x)]
        if b:
            t = r["timings"]
            rows.append((t["prompt_ms"], statistics.mean(x["prompt_ms"] for x in b), t["predicted_n"], t["predicted_ms"],
                         statistics.mean(x["predicted_ms"] / max(x["predicted_n"], 1) for x in b)))
    n = sum(x[2] for x in rows)
    if not n:
        return 0, 0.0, 0.0
    return len(rows), base.pct(sum(x[0] for x in rows), sum(x[1] for x in rows)), base.pct(sum(x[3] for x in rows) / n, sum(x[4] * x[2] for x in rows) / n)


def main():
    names = [x for x in sys.argv[1:] if not x.startswith("--")]
    base.main()
    arms = [base.load(arm) for arm in names]
    refs = [a for a in arms if a["arm"].startswith("ref")]

    print("\n== EXP-0013: each launch on its matched undisturbed requests, against the references")
    print(f"{'arm':10s} {'requests':>8s} {'read':>7s} {'ms/token':>9s} {'ms/token, all':>14s} {'read s, all':>12s}")
    by, kept = {}, {}
    for a in arms:
        n, rd, gen = matched(a, refs)
        flag = f"  under {MIN_MATCHED} requests: repeat" if n < MIN_MATCHED else ""
        print(f"{a['arm']:10s} {n:8d} {rd:+6.1f}% {gen:+8.1f}% {1000 * a['gen_s'] / a['gen_n']:14.2f} {a['read_s']:12.1f}{flag}")
        if n >= MIN_MATCHED:
            key = a["arm"].split("_")[0]
            by.setdefault(key, []).append((rd, gen))
            kept.setdefault(key, []).append(a)
    for key in KEYS:
        if key in by:
            print(f"{key:10s} {len(by[key])} launches: read {statistics.mean(x[0] for x in by[key]):+.1f}%, generation {statistics.mean(x[1] for x in by[key]):+.1f}% per token "
                  f"({', '.join(f'{x[1]:+.1f}%' for x in by[key])})")

    print("\n== EXP-0013: hypotheses")

    def verdict(name, ok, text):
        print(f"{name}: {'HOLDS' if ok else 'FAILS'} - {text}")

    mean = lambda key, k: statistics.mean(x[k] for x in by[key])
    if "counts" in by:
        verdict("H3 (counts)", len(by["counts"]) >= 3 and mean("counts", 1) <= -3 and all(x[1] < 0 for x in by["counts"]) and mean("counts", 0) <= 2,
                f"generation {mean('counts', 1):+.1f}% on the mean (needs -3% or better, every launch below B), read {mean('counts', 0):+.1f}% (needs +2% or less)")
    if "counts" in by and "prof" in by and "ref" in by:
        # the references among themselves: by the matched figures and by the whole sessions, the smaller of the two
        whole = lambda a, k: a["read_s"] if k == 0 else a["gen_s"] / a["gen_n"]
        spread = []
        for k in (0, 1):
            m = [x[k] for x in by["ref"]]
            w = [whole(a, k) for a in kept["ref"]]
            spread.append(min(max(m) - min(m), 100 * (max(w) - min(w)) / statistics.mean(w)))
        d = [abs(mean("counts", k) - mean("prof", k)) for k in (0, 1)]
        verdict("H4 (no cost)", d[0] < spread[0] and d[1] < spread[1],
                f"counts and prof differ by {d[1]:.1f} points in generation and {d[0]:.1f} in reading; the references differ by {spread[1]:.1f} and {spread[0]:.1f}")
    if "deploy" in kept and "ref" in kept:
        a = kept["deploy"][0]
        g = [r["gen_s"] / r["gen_n"] for r in kept["ref"]]
        rd = [r["read_s"] for r in kept["ref"]]
        ok = min(g) <= a["gen_s"] / a["gen_n"] <= max(g) and min(rd) <= a["read_s"] <= max(rd)
        verdict("H6 (the build)", ok, f"deploy {1000 * a['gen_s'] / a['gen_n']:.2f} ms/token and {a['read_s']:.1f} s of reading; the references {1000 * min(g):.2f} to {1000 * max(g):.2f} and {min(rd):.1f} to {max(rd):.1f}")


if __name__ == "__main__":
    main()
