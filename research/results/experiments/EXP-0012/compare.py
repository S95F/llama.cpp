"""EXP-0012: the arms against the references with EXP-0011's tables, then the hypotheses on matched undisturbed requests.

    python compare.py ref_a own_a other_a prose_a ref_b prose_b other_b own_b ref_c > compare.txt

An arm is judged on the requests during which codey-gui stayed off the GPU in the arm and in at least one reference
(every request, if the window was closed and left no log). own*, other* and prose* are launches of one setting each.

The last section was added after the first nine launches were seen: their references drift and the launches page by
different amounts. It gives the same gains by three other readings and is not part of the verdicts.
"""
import importlib.util
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import coverage  # noqa: E402

# EXP-0011's script has the same file name, so it is loaded by path
spec = importlib.util.spec_from_file_location("compare_exp0011", HERE.parent / "EXP-0011" / "compare.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

base.DIR = HERE
base.CAP = Path("C:/nsys/exp0012")
MIN_MATCHED = 33
# hard faults over a session, GiB: the three references of EXP-0011's baseline had 2.4 to 5.8
QUIET_FAULT_GIB = 6.0
KEYS = ("ref", "own", "other", "prose")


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


def ms_token(a):
    return 1000 * a["gen_s"] / a["gen_n"]


def fault_gib(a):
    return a["mem"]["in_session"] * 4096 / 2**30 if a["mem"] else None


def between(a, refs, value):
    """The references' value at the time of launch a: a line between the reference before and the one after."""
    t = a["recs"][0]["t_end"]
    lo = max((r for r in refs if r["recs"][0]["t_end"] < t), key=lambda r: r["recs"][0]["t_end"], default=None)
    hi = min((r for r in refs if r["recs"][0]["t_end"] > t), key=lambda r: r["recs"][0]["t_end"], default=None)
    if lo is None or hi is None:
        return value(lo or hi)
    w = (t - lo["recs"][0]["t_end"]) / (hi["recs"][0]["t_end"] - lo["recs"][0]["t_end"])
    return value(lo) + w * (value(hi) - value(lo))


def other_readings(arms, refs, by_rule, rule):
    group = {key: [a for a in arms if a["arm"].split("_")[0] == key] for key in KEYS}
    rows = {"against the mean of the references (the rule)": {key: by_rule[key] for key in KEYS[1:] if key in by_rule}}

    print(f"\n== not planned: each launch beside the references around it, and its paging (launches under {MIN_MATCHED} matched requests left out)")
    print(f"{'arm':10s} {'start':>6s} {'ms/token':>9s} {'refs then':>10s} {'vs them':>8s} {'read s':>7s} {'vs them':>8s} {'hard-fault GiB':>15s}")
    near = {}
    for a in arms:
        f = fault_gib(a)
        line = f"{a['arm']:10s} {time.strftime('%H:%M', time.localtime(a['recs'][0]['t_end'])):>6s} {ms_token(a):9.2f}"
        if a in refs:
            line += f" {'':>10s} {'':>8s} {a['read_s']:7.1f} {'':>8s}"
        else:
            g, rd = between(a, refs, ms_token), between(a, refs, lambda r: r["read_s"])
            near.setdefault(a["arm"].split("_")[0], []).append(base.pct(ms_token(a), g))
            line += f" {g:10.2f} {base.pct(ms_token(a), g):+7.1f}% {a['read_s']:7.1f} {base.pct(a['read_s'], rd):+7.1f}%"
        print(line + (f" {f:15.2f}" if f is not None else ""))
    rows["against the references before and after, by time"] = {key: -statistics.mean(v) for key, v in near.items()}

    # one slope of ms/token on the fault volume inside the settings, then every setting at the mean volume
    pts = {key: [(fault_gib(a), ms_token(a)) for a in group[key] if fault_gib(a) is not None] for key in KEYS}
    pts = {key: v for key, v in pts.items() if v}
    if "ref" in pts and sum(len(v) - 1 for v in pts.values()) >= 2:
        mx = {key: statistics.mean(x for x, _ in v) for key, v in pts.items()}
        my = {key: statistics.mean(y for _, y in v) for key, v in pts.items()}
        sxx = sum((x - mx[key]) ** 2 for key, v in pts.items() for x, _ in v)
        sxy = sum((x - mx[key]) * (y - my[key]) for key, v in pts.items() for x, y in v)
        slope = sxy / sxx if sxx else 0.0
        at = statistics.mean(x for v in pts.values() for x, _ in v)
        adj = {key: my[key] - slope * (mx[key] - at) for key in pts}
        print(f"\nms/token rises by {slope:.3f} per GiB of hard faults inside the settings ({sum(len(v) for v in pts.values())} launches); "
              f"at {at:.1f} GiB: " + ", ".join(f"{key} {adj[key]:.2f}" for key in pts))
        rows["at one hard-fault volume (the slope above)"] = {key: -base.pct(adj[key], adj["ref"]) for key in pts if key != "ref"}

    calm = {key: [ms_token(a) for a in group[key] if fault_gib(a) is not None and fault_gib(a) <= QUIET_FAULT_GIB] for key in KEYS}
    if calm["ref"]:
        b = statistics.mean(calm["ref"])
        print(f"launches at or under {QUIET_FAULT_GIB:.0f} GiB of hard faults: " + ", ".join(f"{key} {len(calm[key])} of {len(group[key])}" for key in KEYS))
        rows[f"launches at or under {QUIET_FAULT_GIB:.0f} GiB of hard faults only"] = {key: -base.pct(statistics.mean(calm[key]), b) for key in KEYS[1:] if calm[key]}

    print("\n== not planned: the gain in generation per token by each reading, %")
    print(f"{'reading':52s} {'own':>6s} {'other':>6s} {'prose':>6s} {'other/own':>10s} {'prose/own':>10s}")
    for name, g in rows.items():
        cell = lambda key: f"{g[key]:6.1f}" if key in g else f"{'':>6s}"
        ratio = lambda key: f"{g[key] / g['own']:10.2f}" if key in g and g.get("own") else f"{'':>10s}"
        print(f"{name:52s} {cell('own')} {cell('other')} {cell('prose')} {ratio('other')} {ratio('prose')}")
    if rule:
        print(f"{'the coverage rule':52s} {'':>6s} {'':>6s} {'':>6s} {rule.get('other', 0):10.2f} {rule.get('prose', 0):10.2f}")


def main():
    names = [x for x in sys.argv[1:] if not x.startswith("--")]
    base.main()
    arms = [base.load(arm) for arm in names]
    refs = [a for a in arms if a["arm"].startswith("ref")]

    print("\n== EXP-0012: each launch on its matched undisturbed requests, against the references")
    print(f"{'arm':10s} {'requests':>8s} {'read':>7s} {'ms/token':>9s}")
    by, kept = {}, []
    for a in arms:
        n, rd, gen = matched(a, refs)
        flag = f"  under {MIN_MATCHED} requests: repeat" if n < MIN_MATCHED else ""
        print(f"{a['arm']:10s} {n:8d} {rd:+6.1f}% {gen:+8.1f}%{flag}")
        if n >= MIN_MATCHED:
            kept.append(a)
            by.setdefault(a["arm"].split("_")[0], []).append((rd, gen))
    for key in ("ref", "own", "other", "prose"):
        if key in by:
            print(f"{key:10s} {len(by[key])} launches: read {statistics.mean(x[0] for x in by[key]):+.1f}%, generation {statistics.mean(x[1] for x in by[key]):+.1f}% per token "
                  f"({', '.join(f'{x[1]:+.1f}%' for x in by[key])})")

    print("\n== EXP-0012: hypotheses")

    def verdict(name, ok, text):
        print(f"{name}: {'HOLDS' if ok else 'FAILS'} - {text}")

    gain = {key: -statistics.mean(x[1] for x in rows) for key, rows in by.items()}
    rule = {}
    if "own" in by:
        verdict("H1 (own)", len(by["own"]) >= 2 and all(x[1] <= -3 for x in by["own"]), f"generation {', '.join(f'{x[1]:+.1f}%' for x in by['own'])} (needs -3% or better in each of two launches)")
    if "other" in by:
        rd = statistics.mean(x[0] for x in by["other"])
        verdict("H2 (other)", len(by["other"]) >= 2 and gain["other"] >= 3 and all(x[1] < 0 for x in by["other"]) and rd <= 2,
                f"generation {-gain['other']:+.1f}% on the mean (needs -3% or better, every launch below B), read {rd:+.1f}% (needs +2% or less)")
    if "prose" in by and "own" in by:
        verdict("H3 (prose)", gain["prose"] < gain["own"] / 2, f"gain {gain['prose']:.1f}% against {gain['own']:.1f}% for own (needs less than half)")
    if "own" in by:
        use = {name: coverage.counts(coverage.lines(path)) for name, path in coverage.PROFILES.items() if path.exists()}
        c0 = 100 * coverage.DEFAULT_MIB / coverage.TOTAL_MIB
        c_own = coverage.cover(coverage.pinned(use["own"]), use["own"])
        ok, parts = True, []
        for key in ("other", "prose"):
            if key in use:
                c = coverage.cover(coverage.pinned(use[key]), use["own"])
                rule[key] = (c - c0) / (c_own - c0)
            if key in by and key in use:
                pred = gain["own"] * rule[key]
                ok = ok and abs(gain[key] - pred) <= 1.5
                parts.append(f"{key}: coverage {c:.1f}%, predicted {pred:.1f}%, measured {gain[key]:.1f}%")
        if parts:
            verdict("H4 (coverage)", ok, "; ".join(parts) + f" (each needs to be within 1.5 points; own covers {c_own:.1f}% and gains {gain['own']:.1f}%, the default covers {c0:.1f}%)")
    other_readings(kept, [a for a in refs if a in kept], gain, rule)


if __name__ == "__main__":
    main()
