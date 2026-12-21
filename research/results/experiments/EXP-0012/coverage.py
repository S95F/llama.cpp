"""EXP-0012, offline: which experts a pin profile registers, and how much of a session's selections they cover.

    python coverage.py > coverage.txt

Follows ranges_by_use and ranges_by_count in src/llama-moe-cache.cpp: a profile counts the experts of every line with
up to 64 ids (batches of 8 tokens or fewer), and the most selected experts are registered first until the cap.
Here every expert has the same size and ties go by layer and index, not by address.
The coverage of a profile on a session is the share of that session's selections that fall on an expert the profile pins.
"""
import collections
from pathlib import Path

PROFILES = {
    "own": Path("C:/nsys/exp0011/trace_b8.csv"),
    "other": Path("C:/nsys/exp0012/trace_s2.csv"),
    "prose": Path("C:/nsys/exp0005/profile_bcd.csv"),
}
N_LAYER, N_EXPERT = 40, 256
# registered with a profile and in address order, of all host experts (the register_ranges lines of EXP-0011's logs)
PIN_MIB, DEFAULT_MIB, TOTAL_MIB = 7942.51, 7842.20, 18760.47
# generation per token with B8's own profile against the default pinning (EXP-0011, profile_b)
OWN_GAIN = 6.1


def lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",", 5)
            if len(parts) == 6 and parts[1].lstrip("-").isdigit() and parts[2].isdigit() and int(parts[2]) <= 64:
                yield int(parts[1]), [int(e) for e in parts[5].split()]


def counts(rows):
    use = collections.Counter()
    for il, ids in rows:
        for e in ids:
            if 0 <= il < N_LAYER and 0 <= e < N_EXPERT:
                use[(il, e)] += 1
    return use


UNITS = [(il, e) for il in range(N_LAYER) for e in range(N_EXPERT)]
K = int(len(UNITS) * PIN_MIB / TOTAL_MIB)


def pinned(use):
    return set(sorted(UNITS, key=lambda u: (-use.get(u, 0), u))[:K])


def cover(pins, use):
    return 100 * sum(v for u, v in use.items() if u in pins) / sum(use.values())


def main():
    base = 100 * DEFAULT_MIB / TOTAL_MIB
    use = {name: counts(lines(path)) for name, path in PROFILES.items() if path.exists()}
    print(f"a profile pins {K} of {len(UNITS)} experts ({100 * K / len(UNITS):.1f}%); the default pins {base:.1f}% of the bytes in address order")
    for name, u in use.items():
        top = sorted(u.values(), reverse=True)
        print(f"{name:6s} {sum(u.values()):9d} selections on {len(u):5d} experts; the {K} most selected take {100 * sum(top[:K]) / sum(top):.1f}%")

    # the first 64 small batches of B8 (what LLAMA_MOE_PIN_ONLINE=64 counts), and each half of B8
    own_rows = list(lines(PROFILES["own"]))
    first, passes = [], 0
    for il, ids in own_rows:
        passes += il == own_rows[0][0]
        if passes > 64:
            break
        first.append((il, ids))
    half = len(own_rows) // 2
    extra = {"online64": counts(first), "own, first half": counts(own_rows[:half])}
    second = counts(own_rows[half:])

    pins = {name: pinned(u) for name, u in {**use, **extra}.items()}
    targets = [(name, use[name]) for name in ("own", "other") if name in use]
    print("\ncoverage: the share of a session's selections on experts that the profile pins")
    print(f"{'profile':18s} " + " ".join(f"{'on ' + t:>10s}" for t, _ in targets) + f" {'pins shared with own':>21s} {'predicted gain on B8':>21s}")
    c_own = cover(pins["own"], use["own"])
    for name, p in pins.items():
        cells = " ".join(f"{cover(p, u):9.1f}%" for _, u in targets)
        c = cover(p, use["own"])
        print(f"{name:18s} {cells} {100 * len(p & pins['own']) / K:20.1f}% {OWN_GAIN * (c - base) / (c_own - base):20.1f}%")
    print(f"{'default (level 4)':18s} " + " ".join(f"{base:9.1f}%" for _ in targets) + f" {'':>21s} {0.0:20.1f}%")
    print(f"\nthe first half of B8 as the profile of its second half: {cover(pins['own, first half'], second):.1f}%; the second half's own profile: {cover(pinned(second), second):.1f}%")
    print(f"predicted gain = {OWN_GAIN}% x (coverage on own - {base:.1f}) / ({c_own:.1f} - {base:.1f}): generation per token against the default pinning")


if __name__ == "__main__":
    main()
