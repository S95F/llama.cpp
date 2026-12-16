"""EXP-0010: what one batch of a read costs, from the server logs, and what each request uploaded.

    python research/results/experiments/EXP-0010/batches.py rep1 rep2 lv4 lv4b > batches.txt

The server logs the tokens read so far and the time after the batches of a prompt ("prompt processing"), so the
difference of two lines is one batch, or several full ones. With LLAMA_MOE_CACHE_LOG the cache also logs its totals, and
the last totals before a request's timing lines, less the previous request's, are what that request uploaded.
"""
import json
import re
import statistics
import sys
from pathlib import Path

DIR = Path(__file__).parent
CAP = Path("C:/nsys/exp0010")
N_UBATCH = 2048
BINS = [(5, 32), (33, 64), (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 2047), (2048, 2048)]

RE_TASK = re.compile(r"\| task (\d+) \| +(prompt processing, n_tokens = +(\d+), progress = [0-9.]+, t = +([0-9.]+) s|prompt eval time = +([0-9.]+) ms / +(\d+) tokens)")
RE_LARGE = re.compile(r"large batches: (\d+) (experts copied from the cache|uploads of uncached experts), ([0-9.]+) MiB")
RE_SMALL = re.compile(r"ubatch <= 8: hits = (\d+), misses = (\d+) .*uploaded = ([0-9.]+) MiB")


def parse(arm):
    path = CAP / f"server_{arm}.txt"
    tasks = []
    cur = None
    totals = {"up_n": 0, "up_mib": 0.0, "copy_n": 0, "copy_mib": 0.0, "small_mib": 0.0, "hits": 0, "misses": 0}
    seen = False
    for line in open(path, encoding="utf-8", errors="replace"):
        m = RE_LARGE.search(line)
        if m:
            key = "copy" if m.group(2).startswith("experts") else "up"
            totals[key + "_n"] = int(m.group(1))
            totals[key + "_mib"] = float(m.group(3))
            seen = True
            continue
        m = RE_SMALL.search(line)
        if m:
            totals.update(hits=int(m.group(1)), misses=int(m.group(2)), small_mib=float(m.group(3)))
            continue
        m = RE_TASK.search(line)
        if not m:
            continue
        tid = int(m.group(1))
        if cur is None or cur["task"] != tid:
            cur = {"task": tid, "progress": [], "stats_in_task": False}
            tasks.append(cur)
        if m.group(3):
            cur["progress"].append((int(m.group(3)), float(m.group(4))))
        else:
            cur["prompt_ms"] = float(m.group(5))
            cur["prompt_n"] = int(m.group(6))
            # the timing lines come after the generation, so every total since the last request's is this request's
            cur["totals"] = dict(totals)
            cur["stats_in_task"] = seen
            seen = False
    return [t for t in tasks if "prompt_n" in t]


def segments(task):
    out = []
    prev_n, prev_t = 0, 0.0
    for n, t in task["progress"] + [(task["prompt_n"], task["prompt_ms"] / 1000)]:
        if n > prev_n:
            out.append((n - prev_n, t - prev_t))
        prev_n, prev_t = n, t
    return out


def main():
    arms = sys.argv[1:]
    for arm in arms:
        tasks = parse(arm)
        recs = [json.loads(line) for line in open(DIR / f"{arm}.jsonl", encoding="utf-8")]
        assert len(tasks) == len(recs), (arm, len(tasks), len(recs))
        print(f"== {arm}: batches of the reads (the warm-up left out)")
        single = []
        full = []
        for task, rec in zip(tasks, recs):
            if rec["label"] == "warmup":
                continue
            for n, t in segments(task):
                if n <= N_UBATCH:
                    single.append((n, t))
                elif n % N_UBATCH == 0:
                    full.append((n // N_UBATCH, t))
        print(f"{'tokens':>12s} {'n':>4s} {'median s':>9s} {'min':>6s} {'max':>6s} {'ms/token':>9s}")
        for lo, hi in BINS:
            ts = [(n, t) for n, t in single if lo <= n <= hi]
            if ts:
                times = [t for _, t in ts]
                print(f"{lo:5d}-{hi:<6d} {len(ts):4d} {statistics.median(times):9.2f} {min(times):6.2f} {max(times):6.2f} "
                      f"{1000 * sum(times) / sum(n for n, _ in ts):9.2f}")
        tail = [t for n, t in single if n <= 4]
        if tail:
            print(f"{'<= 4':>12s} {len(tail):4d} {statistics.median(tail):9.2f} {min(tail):6.2f} {max(tail):6.2f}")
        if full:
            print(f"   and {sum(k for k, _ in full)} full batches logged {len(full)} lines together: {sum(t for _, t in full) / sum(k for k, _ in full):.2f} s each")
        total_t = sum(t for _, t in single) + sum(t for _, t in full)
        small = sum(t for n, t in single if 32 < n < 1025)
        print(f"   batches of 33 to 1024 tokens take {small:.1f} s of the {total_t:.1f} s logged")

        if not any(t["stats_in_task"] for t in tasks):
            print()
            continue
        print(f"\n== {arm}: uploads per request (MiB). 'large' is the batches over 32 tokens, 'cache' the copies inside the GPU, 'small' the cache path")
        print(f"{'i':>3s} {'label':15s} {'read':>6s} {'read s':>7s} {'large':>9s} {'cache':>8s} {'experts':>8s} {'MiB/tok':>8s} {'small':>9s} {'gen':>4s} {'hit %':>6s}")
        prev = {k: 0 for k in tasks[0]["totals"]}
        carry = 0
        groups = {}
        for task, rec in zip(tasks, recs):
            if not task["stats_in_task"]:
                carry += 1
                print(f"{rec['i']:3d} {rec['label']:15s} {task['prompt_n']:6d} {task['prompt_ms'] / 1000:7.2f}   (no totals logged inside this request: counted in the next line)")
                continue
            d = {k: task["totals"][k] - prev[k] for k in prev}
            prev = dict(task["totals"])
            gen = rec["timings"]["predicted_n"]
            lookups = d["hits"] + d["misses"]
            note = f"  (with the {carry} before)" if carry else ""
            print(f"{rec['i']:3d} {rec['label']:15s} {task['prompt_n']:6d} {task['prompt_ms'] / 1000:7.2f} {d['up_mib']:9.0f} {d['copy_mib']:8.0f} "
                  f"{d['up_n'] + d['copy_n']:8d} {d['up_mib'] / task['prompt_n']:8.2f} {d['small_mib']:9.0f} {gen:4d} {100 * d['hits'] / lookups if lookups else 0:6.1f}{note}")
            if not carry:
                g = groups.setdefault(rec["label"], {"n": 0, "tokens": 0, "s": 0.0, "up": 0.0, "copy": 0.0, "experts": 0})
                g["n"] += 1
                g["tokens"] += task["prompt_n"]
                g["s"] += task["prompt_ms"] / 1000
                g["up"] += d["up_mib"]
                g["copy"] += d["copy_mib"]
                g["experts"] += d["up_n"] + d["copy_n"]
            carry = 0
        print(f"\n{'label':15s} {'n':>3s} {'read':>7s} {'read s':>7s} {'large GiB':>10s} {'GiB/s':>6s} {'MiB/tok':>8s} {'experts/req':>12s}")
        for label, g in groups.items():
            print(f"{label:15s} {g['n']:3d} {g['tokens']:7d} {g['s']:7.2f} {g['up'] / 1024:10.1f} {g['up'] / 1024 / g['s']:6.2f} {g['up'] / g['tokens']:8.2f} {g['experts'] / g['n']:12.0f}")
        last = tasks[-1]["totals"]
        print(f"totals at the last request: large {last['up_mib'] / 1024:.1f} GiB uploaded, {last['copy_mib'] / 1024:.1f} GiB copied inside the GPU; "
              f"small {last['small_mib'] / 1024:.1f} GiB, hit rate {100 * last['hits'] / (last['hits'] + last['misses']):.2f}%")
        print()


if __name__ == "__main__":
    main()
