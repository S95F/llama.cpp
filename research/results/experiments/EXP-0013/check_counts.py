"""EXP-0013: a counts file of LLAMA_MOE_PIN_COUNTS against the selections of a trace (LLAMA_MOE_CACHE_TRACE).

    python check_counts.py counts.dat trace.csv [--passes N] [--minus seed.dat]

Counts the ids of the trace lines with 64 ids or fewer, as the cache does, and compares them with the file expert by
expert. A pass is one such batch through the layers; it starts at the first layer of the file. With --passes only the
first N passes of the trace count, for a file saved before the trace ended. With --minus the counts of another file are
subtracted first, for a run that started from that file. Exit 0 if every count is equal.
"""
import argparse
import collections
import sys


def read_counts(path):
    with open(path, encoding="utf-8") as f:
        if f.readline().split() != ["moe-pin-counts", "1"]:
            sys.exit(f"{path}: not a counts file")
        use = {}
        for line in f:
            p = line.split()
            il, n = int(p[0]), int(p[1])
            if len(p) != 3 + n:
                sys.exit(f"{path}: layer {il} has {len(p) - 3} counts for {n} experts")
            for e, c in enumerate(p[3:]):
                use[(il, e)] = int(c)
    return use


def read_trace(path, first_layer, passes):
    use, n_pass = collections.Counter(), 0
    with open(path, encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split(",", 5)
            if len(p) != 6 or not p[2].isdigit() or int(p[2]) > 64:
                continue
            il = int(p[1])
            if il == first_layer:
                if passes is not None and n_pass == passes:
                    break
                n_pass += 1
            for e in p[5].split():
                use[(il, int(e))] += 1
    return use, n_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("counts")
    ap.add_argument("trace")
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--minus", default=None, help="a counts file to subtract first: the counts the run started from")
    args = ap.parse_args()

    have = read_counts(args.counts)
    if args.minus:
        seed = read_counts(args.minus)
        have = {u: c - seed.get(u, 0) for u, c in have.items()}
    layers = sorted({il for il, _ in have})
    want, n_pass = read_trace(args.trace, layers[0], args.passes)
    outside = sum(c for (il, e), c in want.items() if (il, e) not in have)
    diff = [u for u in have if have[u] != want.get(u, 0)]
    print(f"file: {sum(have.values())} selections on {sum(1 for c in have.values() if c)} of {len(have)} experts in {len(layers)} layers")
    print(f"trace: {sum(want.values())} selections in {n_pass} small batches, {outside} of them on experts that the file does not have")
    print(f"{len(diff)} experts differ" + (f", the first: layer {diff[0][0]} expert {diff[0][1]}: file {have[diff[0]]}, trace {want.get(diff[0], 0)}" if diff else ""))
    ok = not diff and not outside
    print("EQUAL" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
