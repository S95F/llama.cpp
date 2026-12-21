"""EXP-0011: compare the arms of run.sh with the reference launches and check the hypotheses of EXP-0011.md.

    python research/results/experiments/EXP-0011/compare.py [--base=ref2,ref3] ref1 pf2 online64 ... ref3 > compare.txt

The baseline B is the mean of the arms given with --base, or of the arms named ref*. Totals leave the warm-up request out.
An arm named like another with a letter added (pf2b) is the same setting again and is judged in its place.
Times and token counts come from the server's timings in <arm>.jsonl, the cache's counters, the checkpoints and the
prompt cache from the server log, memory from the 1 s typeperf log beside it (rates integrated over the row intervals).
"""
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path

DIR = Path(__file__).parent
CAP = Path("C:/nsys/exp0011")
ONE = ("append_small", "sub_small", "parent_resume")
LONG = ("append_page", "sub_page", "cut_move", "system_changed")
GROUPS = [("one", "appends of one batch", ONE), ("long", "pages, cut moves, system change", LONG),
          ("first", "first request", ("first",)), ("other", "sub-agent start, topic, user turn", ("sub_first", "topic", "user_turn"))]

RE_TASK = re.compile(r"\| task (\d+) \| +(prompt processing, n_tokens = +(\d+), progress = [0-9.]+, t = +([0-9.]+) s|prompt eval time = +([0-9.]+) ms / +(\d+) tokens)")
RE_LARGE = re.compile(r"large batches: (\d+) (experts copied from the cache|uploads of uncached experts), ([0-9.]+) MiB")
RE_SMALL = re.compile(r"ubatch <= 8: hits = (\d+), misses = (\d+) .*uploaded = ([0-9.]+) MiB")
RE_PIN = re.compile(r"registered ([0-9.]+) MiB of host experts as pinned memory \(([0-9.]+) MiB left pageable\)")
COUNTS = {"ckpt made": "created context checkpoint", "ckpt restored": "restored context checkpoint", "ckpt thinned": "too close to a later one",
          "ckpt invalid": "erased invalidated context checkpoint", "ckpt over limit": "erasing old context checkpoint",
          "full re-read": "forcing full prompt re-processing", "pc saves": "prompt cache save took", "pc restores": "prompt cache restore took"}


def parse_log(arm):
    path = CAP / f"server_{arm}.txt"
    if not path.exists():
        path = DIR / f"server_{arm}_extract.txt"
    out = {"counts": {k: 0 for k in COUNTS}, "per_task": [], "pin": None, "online_ms": None, "compute_mib": None, "n_ubatch": None, "cache_state": None}
    totals = {"up_mib": 0.0, "copy_mib": 0.0, "small_mib": 0.0, "hits": 0, "misses": 0}
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        for key, phrase in COUNTS.items():
            if phrase in line:
                out["counts"][key] += 1
        m = RE_LARGE.search(line)
        if m:
            totals["copy_mib" if m.group(2).startswith("experts") else "up_mib"] = float(m.group(3))
            continue
        m = RE_SMALL.search(line)
        if m:
            totals.update(hits=int(m.group(1)), misses=int(m.group(2)), small_mib=float(m.group(3)))
            continue
        m = RE_PIN.search(line)
        if m:
            out["pin"] = (float(m.group(1)), float(m.group(2)))
        m = re.search(r"pinned the experts most selected in (\d+) small batches in ([0-9.]+) ms", line)
        if m:
            out["online_ms"] = float(m.group(2))
            out["online_after_tasks"] = len(out["per_task"])
        m = re.search(r"CUDA0 compute buffer size = +([0-9.]+) MiB", line)
        if m:
            out["compute_mib"] = float(m.group(1))
        m = re.search(r"n_ubatch += (\d+)", line)
        if m:
            out["n_ubatch"] = int(m.group(1))
        m = re.search(r"cache state: (\d+) prompts, ([0-9.]+) MiB", line)
        if m:
            out["cache_state"] = (int(m.group(1)), float(m.group(2)))
        m = RE_TASK.search(line)
        if m and not m.group(3):
            tid = int(m.group(1))
            if cur != tid:
                cur = tid
                # the timing lines come after the generation, so the totals logged so far are this request's
                out["per_task"].append(dict(totals))
    out["final"] = dict(totals)
    return out


def parse_typeperf(path):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            try:
                t = time.mktime(time.strptime(row[0][:19], "%m/%d/%Y %H:%M:%S")) + float("0" + row[0][19:])
                rows.append((t, [float(v) if v.strip() else None for v in row[1:]]))
            except (ValueError, IndexError):
                continue
    return rows


def memory(arm, t0, t1):
    path = CAP / f"mem_{arm}.csv"
    if not path.exists():
        return None
    rows = parse_typeperf(path)
    avail = [v[0] for t, v in rows if t0 <= t <= t1 and v[0] is not None]
    out = {"n": len(avail), "avail_median": statistics.median(avail) if avail else None, "avail_min": min(avail) if avail else None}
    for name, col in (("in", 1), ("reads", 2), ("out", 3)):
        for key, lo, hi in (("session", t0, t1), ("launch", 0, 1e18)):
            total = 0.0
            for (tp, _), (t, v) in zip(rows, rows[1:]):
                if v[col] is not None and lo <= t <= hi:
                    total += v[col] * (t - tp)
            out[f"{name}_{key}"] = total
    return out


def gpu(arm):
    used = []
    with open(DIR / f"gpu_{arm}.csv", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"(\d+) MiB", line)
            if m:
                used.append(int(m.group(1)))
    return max(used) if used else None


def watched(arm):
    out = {}
    for path in sorted(CAP.glob(f"gpu_*_{arm}.csv")):
        name = path.name[len("gpu_"):-len(f"_{arm}.csv")]
        sums = [sum(v for v in vals if v is not None) for _, vals in parse_typeperf(path)]
        if sums:
            out[name] = (len(sums), statistics.mean(sums), max(sums), 100 * sum(1 for v in sums if v > 0.5) / len(sums))
    return out


def quiet_requests(arm, recs, name="codey-gui", limit=0.5):
    """The requests during which the watched process stayed off the GPU: no 5 s sample that overlaps the request is above the limit."""
    path = CAP / f"gpu_{name}_{arm}.csv"
    if not path.exists():
        return None
    samples = [(t, sum(v for v in vals if v is not None)) for t, vals in parse_typeperf(path)]
    quiet = set()
    for r in recs:
        t1 = r["t_end"]
        t0 = t1 - r["wall_ms"] / 1000
        inside = [v for t, v in samples if t0 < t <= t1 + 5]
        if inside and max(inside) <= limit:
            quiet.add(r["i"])
    return quiet


def gpu_memory(arm):
    """Dedicated and shared GPU memory of the server (the process that holds the most) and of the others on its adapter, per 5 s sample."""
    path = CAP / f"gpumem_{arm}.csv"
    if not path.exists():
        return None
    samples = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.strip().split(",")
        if len(parts) != 4 or not parts[3].lstrip("-").isdigit():
            continue
        # a process has one instance per adapter
        m = re.match(r"pid_(\d+)_(luid_\w+?)_phys", parts[1])
        if m:
            samples.setdefault(parts[0], {}).setdefault((m.group(2), int(m.group(1))), {})[parts[2].split()[0]] = int(parts[3])
    totals = {}
    for procs in samples.values():
        for pid, v in procs.items():
            totals[pid] = max(totals.get(pid, 0), v.get("dedicated", 0))
    if not totals:
        return None
    server = max(totals, key=totals.get)
    rows = []
    for t in sorted(samples):
        procs = samples[t]
        if server in procs:
            rows.append((t, procs[server].get("dedicated", 0), procs[server].get("shared", 0), sum(v.get("dedicated", 0) for pid, v in procs.items() if pid != server and pid[0] == server[0])))
    return rows


def load(arm):
    recs = [json.loads(line) for line in open(DIR / f"{arm}.jsonl", encoding="utf-8")]
    info = json.load(open(DIR / f"{arm}.jsonl.summary.json", encoding="utf-8"))["info"]
    a = {"arm": arm, "recs": recs, "info": info, "log": parse_log(arm), "errors": [r["i"] for r in recs if r.get("error") or r.get("status") != 200]}
    body = [r for r in recs if r["label"] != "warmup"]
    t = lambda rs, key: sum(r["timings"][key] for r in rs)
    a["read_s"] = t(body, "prompt_ms") / 1000
    a["gen_s"] = t(body, "predicted_ms") / 1000
    a["read_n"] = t(body, "prompt_n")
    a["gen_n"] = t(body, "predicted_n")
    a["reused_n"] = t(body, "cache_n")
    for key, _, labels in GROUPS:
        rs = [r for r in body if r["label"] in labels]
        a[key + "_s"] = t(rs, "prompt_ms") / 1000
        a[key + "_n"] = t(rs, "prompt_n")
        a[key + "_k"] = len(rs)
    warm = recs[0]["timings"]
    a["warm"] = (warm["prompt_n"], warm["prompt_ms"] / 1000, warm["predicted_n"], warm["predicted_ms"] / 1000)
    a["mem"] = memory(arm, recs[0]["t_end"], recs[-1]["t_end"])
    a["quiet"] = quiet_requests(arm, recs)
    a["gpu_peak"] = gpu(arm)
    a["private"] = (recs[0]["private_mib"], recs[-1]["private_mib"])
    a["ws_max"] = max(r["ws_mib"] for r in recs)
    a["avail_req"] = (min(r["avail_mib"] for r in body), statistics.median(r["avail_mib"] for r in body))
    log = a["log"]
    if len(log["per_task"]) == len(recs):
        first, last = log["per_task"][0], log["final"]
        d = {k: last[k] - first[k] for k in last}
        lookups = d["hits"] + d["misses"]
        a["cache"] = {"hit": 100 * d["hits"] / lookups if lookups else 0.0, "small_gib": d["small_mib"] / 1024, "up_gib": d["up_mib"] / 1024, "copy_gib": d["copy_mib"] / 1024}
        # uploads of the batches above 32 tokens per group; a request with no totals logged inside it is counted with the next one
        up = {key: 0.0 for key, _, _ in GROUPS}
        prev = first["up_mib"]
        for r, tot in zip(recs[1:], log["per_task"][1:]):
            for key, _, labels in GROUPS:
                if r["label"] in labels:
                    up[key] += (tot["up_mib"] - prev) / 1024
            prev = tot["up_mib"]
        a["up_group"] = up
    else:
        a["cache"] = None
    return a


def pct(x, base):
    return 100 * (x - base) / base


def main():
    names = [x for x in sys.argv[1:] if not x.startswith("--")]
    base_names = [x[len("--base="):].split(",") for x in sys.argv[1:] if x.startswith("--base=")]
    arms = [load(arm) for arm in names]
    refs = [a for a in arms if (a["arm"] in base_names[0] if base_names else a["arm"].startswith("ref"))]
    if not refs:
        sys.exit("no reference arm")
    print(f"B: the mean of {', '.join(a['arm'] for a in refs)}\n")
    keys = ["read_s", "gen_s", "one_s", "long_s", "first_s", "other_s"]
    B = {k: statistics.mean(a[k] for a in refs) for k in keys}
    B["gen_per"] = statistics.mean(a["gen_s"] / a["gen_n"] for a in refs)
    by = {a["arm"]: a for a in arms}

    print("== session totals (65 requests, the warm-up left out). B is the mean of the ref arms")
    print(f"{'arm':10s} {'read tok':>9s} {'reused':>9s} {'read s':>7s} {'vs B':>7s} {'gen tok':>8s} {'gen s':>7s} {'ms/tok':>7s} {'vs B':>7s} {'read+gen':>9s} {'vs B':>7s} {'errors':>6s}")
    for a in arms:
        per = a["gen_s"] / a["gen_n"]
        print(f"{a['arm']:10s} {a['read_n']:9d} {a['reused_n']:9d} {a['read_s']:7.1f} {pct(a['read_s'], B['read_s']):+6.1f}% {a['gen_n']:8d} {a['gen_s']:7.1f} "
              f"{1000 * per:7.2f} {pct(per, B['gen_per']):+6.1f}% {a['read_s'] + a['gen_s']:9.1f} {pct(a['read_s'] + a['gen_s'], B['read_s'] + B['gen_s']):+6.1f}% {len(a['errors']):6d}")
    if len(refs) > 1:
        r = [a["read_s"] for a in refs]
        g = [a["gen_s"] for a in refs]
        print(f"the ref arms differ by {100 * (max(r) - min(r)) / B['read_s']:.1f}% (read) and {100 * (max(g) - min(g)) / B['gen_s']:.1f}% (generation)")

    print("\n== read time by kind of request, s (and against B)")
    print(f"{'arm':10s} " + " ".join(f"{name[:26]:>26s}" for _, name, _ in GROUPS))
    for a in arms:
        print(f"{a['arm']:10s} " + " ".join(f"{a[k + '_n']:8d} tok {a[k + '_s']:6.1f} {pct(a[k + '_s'], B[k + '_s']):+5.1f}%" for k, _, _ in GROUPS))

    print("\n== the long reads one by one: tokens read and seconds")
    print(f"{'request':22s} " + " ".join(f"{a['arm'][:13]:>13s}" for a in arms))
    for r in refs[0]["recs"]:
        if r["label"] in LONG:
            cells = [a["recs"][r["i"]]["timings"] for a in arms]
            print(f"{r['i']:3d} {r['label']:18s} " + " ".join(f"{c['prompt_n']:6d} {c['prompt_ms'] / 1000:6.2f}" for c in cells))

    print("\n== requests whose tokens read or reused differ from the first ref arm")
    base = refs[0]["recs"]
    for a in arms:
        diff = [(r["i"], r["label"], b["timings"]["prompt_n"], b["timings"]["cache_n"], r["timings"]["prompt_n"], r["timings"]["cache_n"])
                for r, b in zip(a["recs"], base) if (r["timings"]["prompt_n"], r["timings"]["cache_n"]) != (b["timings"]["prompt_n"], b["timings"]["cache_n"])]
        gen = sum(1 for r, b in zip(a["recs"], base) if r["timings"]["predicted_n"] != b["timings"]["predicted_n"])
        print(f"{a['arm']:10s} {len(diff)} of {len(base)} differ; generated counts differ in {gen}")
        for i, label, bn, bc, n, c in diff[:12]:
            print(f"{'':10s}   request {i} {label}: read {bn} -> {n}, reused {bc} -> {c}")

    print("\n== the cache's counters over the session, the pinned experts, the server's own state")
    print(f"{'arm':10s} {'hit %':>6s} {'cache GiB':>10s} {'large GiB':>10s} {'copied':>7s} {'pinned MiB':>11s} {'compute MiB':>12s} {'ub':>5s}  checkpoints made/restored/thinned/invalid/over, full re-reads, prompt cache saves/restores, at the end")
    for a in arms:
        log, c = a["log"], a["cache"]
        n = log["counts"]
        cache = f"{c['hit']:6.2f} {c['small_gib']:10.1f} {c['up_gib']:10.1f} {c['copy_gib']:7.1f}" if c else f"{'(log does not match the requests)':>36s}"
        pin = f"{log['pin'][0]:11.0f}" if log["pin"] else f"{'-':>11s}"
        state = f"{log['cache_state'][0]} prompts {log['cache_state'][1]:.0f} MiB" if log["cache_state"] else "-"
        print(f"{a['arm']:10s} {cache} {pin} {log['compute_mib'] or 0:12.0f} {log['n_ubatch'] or 0:5d}  "
              f"{n['ckpt made']}/{n['ckpt restored']}/{n['ckpt thinned']}/{n['ckpt invalid']}/{n['ckpt over limit']}, {n['full re-read']}, {n['pc saves']}/{n['pc restores']}, {state}")
        if log["online_ms"] is not None:
            print(f"{'':10s}   online pinning registered after {log['online_after_tasks']} finished requests, in {log['online_ms']:.0f} ms")
    if all(a.get("up_group") for a in arms):
        print(f"\n{'uploads of batches above 32 tokens, GiB':40s} " + " ".join(f"{k:>8s}" for k, _, _ in GROUPS))
        for a in arms:
            print(f"{a['arm']:40s} " + " ".join(f"{a['up_group'][k]:8.1f}" for k, _, _ in GROUPS))

    print("\n== memory (MiB unless marked). The 1 s log is cut to the session; faults and pagefile writes are integrated over it")
    print(f"{'arm':10s} {'avail before':>12s} {'median':>7s} {'min':>6s} {'hard-fault GiB':>15s} {'page reads':>11s} {'pagefile out GiB':>17s} {'private first':>14s} {'last':>7s} {'ws max':>7s} {'GPU peak':>9s} {'load s':>7s} {'stop':>6s}")
    for a in arms:
        m = a["mem"]
        mem = (f"{m['avail_median']:7.0f} {m['avail_min']:6.0f} {m['in_session'] * 4096 / 2**30:15.2f} {m['reads_session']:11.0f} {m['out_session'] * 4096 / 2**30:17.2f}"
               if m and m["n"] else f"{'(no memory log)':>60s}")
        print(f"{a['arm']:10s} {a['info']['start']['avail_mib']:12d} {mem} {a['private'][0]:14d} {a['private'][1]:7d} {a['ws_max']:7d} {a['gpu_peak'] or 0:9d} "
              f"{a['info']['load_s']:7.1f} {a['info'].get('server_stop', '?'):>6s}")

    print("\n== the warm-up request and the other GPU users")
    for a in arms:
        w = a["warm"]
        other = ", ".join(f"{name} mean {mean:.1f}% max {peak:.1f}%, above 0.5% in {busy:.0f}% of {n} samples" for name, (n, mean, peak, busy) in watched(a["arm"]).items()) or "no log"
        print(f"{a['arm']:10s} warm-up read {w[0]} tokens in {w[1]:6.2f} s, generated {w[2]} in {w[3]:6.2f} s ({1000 * w[3] / max(w[2], 1):.1f} ms/token); {other}")

    mems = [(a["arm"], gpu_memory(a["arm"])) for a in arms]
    if any(rows for _, rows in mems):
        print("\n== GPU memory by process, MiB, 5 s samples while the server was up (counters of committed memory, not of what is in the card)")
        print(f"{'arm':10s} {'samples':>7s} {'server dedicated min':>21s} {'median':>7s} {'max':>6s} {'server shared min':>18s} {'max':>6s} {'others dedicated min':>21s} {'median':>7s} {'max':>6s}")
        for name, rows in mems:
            if rows:
                d, sh, o = [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]
                print(f"{name:10s} {len(rows):7d} {min(d):21d} {statistics.median(d):7.0f} {max(d):6d} {min(sh):18d} {max(sh):6d} {min(o):21d} {statistics.median(o):7.0f} {max(o):6d}")

    print("\n== the same against B on the requests that ran with codey-gui off the GPU in the arm and in a base arm")
    print(f"{'arm':10s} {'requests':>8s} {'read s':>7s} {'B':>7s} {'vs B':>7s} {'long reads':>10s} {'vs B':>7s} {'one batch':>9s} {'vs B':>7s} {'gen tok':>8s} {'ms/tok':>7s} {'B':>7s} {'vs B':>7s}")
    quiet_vs = {}
    for a in arms:
        if a["quiet"] is None or any(x["quiet"] is None for x in refs):
            continue
        rows = []
        for r in a["recs"][1:]:
            if r["i"] not in a["quiet"]:
                continue
            base_recs = [x["recs"][r["i"]] for x in refs if r["i"] in x["quiet"] and x is not a]
            if not base_recs:
                continue
            rows.append((r["label"], r["timings"]["prompt_ms"] / 1000, statistics.mean(b["timings"]["prompt_ms"] for b in base_recs) / 1000,
                         r["timings"]["predicted_n"], r["timings"]["predicted_ms"],
                         statistics.mean(b["timings"]["predicted_ms"] / max(b["timings"]["predicted_n"], 1) for b in base_recs)))
        if not rows:
            print(f"{a['arm']:10s} {0:8d}")
            continue
        rd, rb = sum(x[1] for x in rows), sum(x[2] for x in rows)
        ld, lb = sum(x[1] for x in rows if x[0] in LONG), sum(x[2] for x in rows if x[0] in LONG)
        od, ob = sum(x[1] for x in rows if x[0] in ONE), sum(x[2] for x in rows if x[0] in ONE)
        gn = sum(x[3] for x in rows)
        gd = sum(x[4] for x in rows) / gn
        # the base's time per token, weighted by the arm's tokens per request
        gb = sum(x[5] * x[3] for x in rows) / gn
        quiet_vs[a["arm"]] = (pct(rd, rb), pct(gd, gb), pct(ld, lb) if lb else None, pct(od, ob) if ob else None, len(rows))
        print(f"{a['arm']:10s} {len(rows):8d} {rd:7.1f} {rb:7.1f} {pct(rd, rb):+6.1f}% {ld:10.1f} {pct(ld, lb) if lb else 0:+6.1f}% {od:9.1f} {pct(od, ob) if ob else 0:+6.1f}% {gn:8d} {gd:7.2f} {gb:7.2f} {pct(gd, gb):+6.1f}%")

    print("\n== hypotheses")

    def verdict(name, ok, text):
        print(f"{name}: {'HOLDS' if ok else 'FAILS'} - {text}")

    def gen_read(arm):
        a = by[arm]
        return pct(a["gen_s"] / a["gen_n"], B["gen_per"]), pct(a["read_s"], B["read_s"])

    for h, arm in (("H1", "pf2"), ("H1 again", "pf2b"), ("H2", "online64"), ("H2 again", "online64b"), ("H2 by rule", "profile"), ("H2 by rule again", "profile_b")):
        if arm in by:
            g, r = gen_read(arm)
            verdict(f"{h} ({arm})", g <= -3 and r <= 2, f"generation {g:+.1f}% per token (needs -3% or better), read {r:+.1f}% (needs +2% or less)")
    if "ram2048" in by:
        a = by["ram2048"]
        same = all((r["timings"]["prompt_n"], r["timings"]["cache_n"]) == (b["timings"]["prompt_n"], b["timings"]["cache_n"]) for r, b in zip(a["recs"], base))
        if a["mem"] and all(x["mem"] for x in refs):
            gain = a["mem"]["avail_median"] - statistics.mean(x["mem"]["avail_median"] for x in refs)
            verdict("H3 (ram2048)", same and gain >= 1536, f"tokens read and reused equal ref's: {same}; median available RAM {gain:+.0f} MiB against B (needs +1,536)")
        else:
            print(f"H3 (ram2048): tokens equal ref's: {same}; no memory log to judge the RAM part")
    for arm in ("ub4096", "ub4096c"):
        if arm in by:
            a = by[arm]
            g, r = gen_read(arm)
            lng, one = pct(a["long_s"], B["long_s"]), pct(a["one_s"], B["one_s"])
            if arm == "ub4096":
                verdict("H4 (ub4096)", not a["errors"] and g <= 2 and lng <= -15 and one <= 2,
                        f"(i) errors {len(a['errors'])}, generation {g:+.1f}% per token (needs +2% or less); (ii) long reads {lng:+.1f}% (needs -15% or better); (iii) appends of one batch {one:+.1f}% (needs +2% or less)")
            else:
                tot = pct(a["read_s"] + a["gen_s"], B["read_s"] + B["gen_s"])
                verdict("H4 by rule (ub4096c)", tot <= -3, f"read plus generation {tot:+.1f}% (needs -3% or better); generation {g:+.1f}% per token, long reads {lng:+.1f}%, appends of one batch {one:+.1f}%")
    if "ram2048" in by:
        base5 = by["ram2048"]
        for arm in ("pin10240", "pin12288"):
            if arm in by:
                a = by[arm]
                r = pct(a["read_s"], base5["read_s"])
                g = pct(a["gen_s"] / a["gen_n"], base5["gen_s"] / base5["gen_n"])
                out = f", pagefile output {a['mem']['out_launch'] * 4096 / 2**30:.2f} GiB over the launch" if a["mem"] else ""
                verdict(f"H5 ({arm} against ram2048)", r <= -3 and g <= 1, f"read {r:+.1f}% (needs -3% or better), generation {g:+.1f}% per token (needs +1% or less){out}")
    for a in arms:
        if a["arm"].startswith("combo"):
            gain = (B["read_s"] + B["gen_s"]) - (a["read_s"] + a["gen_s"])
            print(f"H6 ({a['arm']}): gain {gain:+.1f} s of read plus generation against B; compare with half the sum of its parts' gains, by hand from the first table")


if __name__ == "__main__":
    main()
