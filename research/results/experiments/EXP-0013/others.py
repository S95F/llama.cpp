"""EXP-0013: who drew on the card's 3D engine beside each launch (gpu3d_<arm>.csv, 5 s samples).

    python others.py arm [arm ...]

The server is the process with more than 4000 MiB dedicated in gpumem_<arm>.csv and is left out. Processes are named by
their pid as the task list has them now, so a process that ended since has no name. The csv headers carry the name of
the machine: only the pid is taken from them. This log does not enter a verdict.
"""
import collections
import csv
import re
import subprocess
import sys
from pathlib import Path

CAP = Path("C:/nsys/exp0013")


def names_now():
    out = subprocess.run(["tasklist", "/NH", "/FO", "CSV"], capture_output=True, text=True).stdout
    return {int(r[1]): r[0] for r in csv.reader(out.splitlines()) if len(r) > 1 and r[1].isdigit()}


def server_pid(arm):
    best = {}
    for line in (CAP / f"gpumem_{arm}.csv").read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split(",")
        m = re.match(r"pid_(\d+)_", p[1]) if len(p) == 4 else None
        if m and "dedicated" in p[2].lower() and p[3].isdigit():
            best[int(m.group(1))] = max(best.get(int(m.group(1)), 0), int(p[3]))
    return next((pid for pid, mib in best.items() if mib > 4000), None)


def engines(arm):
    """per pid, the 3D use summed over its engines, one value per sample"""
    with open(CAP / f"gpu3d_{arm}.csv", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.reader(f))
    pids = [int(m.group(1)) if (m := re.search(r"pid_(\d+)_", h)) else None for h in rows[0]]
    use = collections.defaultdict(list)
    for row in rows[1:]:
        if len(row) != len(pids):
            continue
        now = collections.Counter()
        for pid, v in zip(pids[1:], row[1:]):
            try:
                now[pid] += float(v)
            except ValueError:
                pass
        for pid in set(pids[1:]):
            use[pid].append(now[pid])
    return use


def main():
    name = names_now()
    print("arm        samples  others: mean %   max %  samples above 5%   the largest (mean %, max %)")
    for arm in sys.argv[1:]:
        use = engines(arm)
        use.pop(server_pid(arm), None)
        n = max(len(v) for v in use.values())
        total = [sum(v[i] for v in use.values() if i < len(v)) for i in range(n)]
        top = sorted(use.items(), key=lambda kv: -sum(kv[1]))[:3]
        text = ", ".join(f"{name.get(pid, 'ended')} {sum(v) / len(v):.1f} {max(v):.1f}" for pid, v in top if max(v) >= 0.5)
        print(f"{arm:<10} {n:>7} {sum(total) / n:>15.2f} {max(total):>7.1f} {sum(1 for t in total if t > 5):>17}   {text or 'none above 0.5%'}")


if __name__ == "__main__":
    main()
