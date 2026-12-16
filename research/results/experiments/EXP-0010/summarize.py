"""EXP-0010: compare the arms of run.sh and check the hypotheses of EXP-0010.md.

    python research/results/experiments/EXP-0010/summarize.py [arm ...] > summary.txt
"""
import csv
import json
import sys
from pathlib import Path

DIR = Path(__file__).parent
CAP = Path("C:/nsys/exp0010")
APPENDS = {"append_small", "append_page", "sub_small", "sub_page"}


def load(arm):
    recs = [json.loads(line) for line in open(DIR / f"{arm}.jsonl", encoding="utf-8")]
    summary = json.loads((DIR / f"{arm}.jsonl.summary.json").read_text(encoding="utf-8"))
    return recs, summary


def gpu_log(arm):
    path = DIR / f"gpu_{arm}.csv"
    if not path.exists():
        return None
    rows = list(csv.reader(open(path, encoding="utf-8")))[1:]
    util = [float(r[1].split()[0]) for r in rows if len(r) >= 4]
    mem = [float(r[3].split()[0]) for r in rows if len(r) >= 4]
    return {"samples": len(util), "util_mean": sum(util) / len(util), "mem_max": max(mem)}


def other_log(arm):
    # the watched process: the sum of its GPU engines per sample
    path = CAP / f"gpu_other_{arm}.csv"
    if not path.exists():
        return None
    sums = []
    for r in list(csv.reader(open(path, encoding="utf-8", errors="replace")))[1:]:
        vals = [float(v) for v in r[1:] if v.strip()]
        if vals:
            sums.append(sum(vals))
    if not sums:
        return None
    return {"samples": len(sums), "mean": sum(sums) / len(sums), "max": max(sums), "over_5": sum(1 for v in sums if v > 5)}


def main():
    arms = sys.argv[1:] or [p.name[:-len(".jsonl")] for p in sorted(DIR.glob("*.jsonl"))]
    data = {arm: load(arm) for arm in arms}

    print("== runs")
    for arm, (recs, s) in data.items():
        info = s["info"]
        t = s["session"]
        print(f"{arm}: build {info.get('build_info')}, load {info.get('load_s')} s, stop {info.get('server_stop')}, "
              f"{len(recs)} requests, timings from the log for {info.get('timings_from_log', [])}")
        print(f"   session: read {t['read_tokens']} tokens in {t['read_s']:.1f} s ({t['read_tok_s']} tok/s), reused {t['reused_tokens']}, "
              f"generated {t['gen_tokens']} in {t['gen_s']:.1f} s ({t['gen_tok_s']} tok/s), other {t['other_s']:.1f} s, read share {100 * t['read_share']:.1f}%")
        ws = [r["ws_mib"] for r in recs if "ws_mib" in r]
        pv = [r["private_mib"] for r in recs if "private_mib" in r]
        av = [r["avail_mib"] for r in recs if "avail_mib" in r]
        print(f"   memory MiB: working set {ws[0]} -> {ws[-1]} (max {max(ws)}), private {pv[0]} -> {pv[-1]} (max {max(pv)}), available {av[0]} -> {av[-1]} (min {min(av)})")
        g = gpu_log(arm)
        if g:
            print(f"   gpu: {g['samples']} samples, mean utilization {g['util_mean']:.0f}%, max memory used {g['mem_max']:.0f} MiB")
        o = other_log(arm)
        if o:
            print(f"   watched process: {o['samples']} samples, GPU engines mean {o['mean']:.1f}%, max {o['max']:.1f}%, {o['over_5']} samples over 5%")

    print("\n== by label (read tokens, read s, generated tokens, generate s)")
    labels = list(next(iter(data.values()))[1]["by_label"])
    print(f"{'label':15s} {'n':>3s} " + " ".join(f"{arm:>34s}" for arm in data))
    for label in labels:
        cells = []
        n = 0
        for arm, (_, s) in data.items():
            row = s["by_label"].get(label)
            n = row["n"] if row else n
            cells.append(f"{row['read_tokens']:7d} {row['read_s']:8.2f} {row['gen_tokens']:6d} {row['gen_s']:8.2f}" if row else "")
        print(f"{label:15s} {n:3d} " + " ".join(f"{c:>34s}" for c in cells))

    print("\n== tokens read and reused per request, equal in every arm?")
    first = next(iter(data.values()))[0]
    diff = 0
    for i, r in enumerate(first):
        key = [(recs[i].get("timings", {}).get("prompt_n"), recs[i].get("timings", {}).get("cache_n")) for recs, _ in data.values() if i < len(recs)]
        if len(set(key)) > 1:
            diff += 1
            print(f"   request {i} ({r['label']}): (read, reused) = {key}")
    print(f"   {len(first) - diff} of {len(first)} requests equal")

    print("\n== requests other than appends (read, reused, read s per arm)")
    for i, r in enumerate(first):
        if r["label"] in APPENDS or r["label"] == "warmup":
            continue
        cells = []
        for recs, _ in data.values():
            t = recs[i].get("timings", {}) if i < len(recs) else {}
            cells.append(f"{t.get('prompt_n', 0):6d} {t.get('cache_n', 0):6d} {t.get('prompt_ms', 0) / 1000:6.2f}")
        print(f"   {i:3d} {r['label']:15s} " + " | ".join(cells))

    print("\n== hypotheses")
    for arm, (recs, s) in data.items():
        fit = s["one_ubatch_fit"] or {}
        t = s["session"]
        print(f"{arm}:")
        print(f"   H1 one-ubatch read: {fit.get('intercept_ms')} ms + {fit.get('ms_per_token')} ms per token, n = {fit.get('n')}, r2 = {fit.get('r2')} "
              f"-> {'holds' if fit and fit['intercept_ms'] >= 600 else 'falsified'}")
        print(f"   H2 read share {100 * t['read_share']:.1f}% -> {'inside' if 0.30 <= t['read_share'] <= 0.60 else 'outside'} 30 to 60%")
        last = {}
        worst = 0
        bad = []
        for r in recs:
            tm = r.get("timings")
            if not tm:
                continue
            prev = last.get(r["conv"])
            if prev is not None and r["label"] in APPENDS:
                lost = prev - tm.get("cache_n", 0)
                worst = max(worst, lost)
                if lost > 8:
                    bad.append((r["i"], r["label"], lost))
            last[r["conv"]] = tm["prompt_n"] + tm.get("cache_n", 0)
        print(f"   H3 appends: the most tokens of the previous prompt read again is {worst}; over 8 in {len(bad)} requests {bad[:12]}")
        for x in s["reread"]:
            print(f"   reread: request {x['i']} ({x['label']}) reused {x['reused']} of {x['prev_prompt_tokens']}, read {x['read']} in {x['read_s']} s")

    reps = [arm for arm in data if arm.startswith("rep")]
    if "lv4" in data and reps:
        lv = data["lv4"][1]["session"]
        for k in ("read_s", "gen_s"):
            mean = sum(data[a][1]["session"][k] for a in reps) / len(reps)
            print(f"H8 {k}: lv4 {lv[k]:.1f} against the reps' mean {mean:.1f} ({100 * (lv[k] / mean - 1):+.1f}%)")


if __name__ == "__main__":
    main()
