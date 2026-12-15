"""EXP-0009: check a hybrid-policy selection trace (LLAMA_MOE_CACHE_TRACE) group by group.

    python decompose.py scripts/moe-cache-tune.py layout.json MIB hybrid.csv [--slru slru.csv] [--classlru classlru.csv]

Each group with slots for one token's experts or more must plan like upstream's ClassLRU: every call is compared with
moe-cache-tune.py's ClassLRU replayed on the hybrid trace, and with the --classlru hardware trace if given. Each smaller
group must plan like the SLRU: every call is compared with the --slru hardware trace. The reference traces must select
the same experts call by call (the router does not depend on the policy). Exit code 1 if anything differs.
"""
import argparse, csv, importlib.util, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("tune")
ap.add_argument("layout")
ap.add_argument("mib", type=int)
ap.add_argument("hybrid")
ap.add_argument("--slru")
ap.add_argument("--classlru")
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("tune", args.tune)
tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune)
lay = json.load(open(args.layout))
ne = lay["n_expert"]
n_used = 8
tot = sum(sum(g["per_tensor_bytes"]) * ne * len(g["layers"]) for g in lay["groups"])
groups, gof = [], {}
for ig, g in enumerate(lay["groups"]):
    G = tune.Group()
    G.n_expert = ne; G.layers = g["layers"]; G.split = 1.0; G.split_sum = 1.0
    G.host_bytes = sum(g["per_tensor_bytes"]) * ne * len(g["layers"]); G.dev_host_bytes = tot
    G.alignment = 256; G.nb2 = g["per_tensor_bytes"]; G.expert_bytes = sum(g["per_tensor_bytes"])
    n = tune.n_slots_of(G, args.mib, 0, n_used)
    n_token = n_used * len(G.layers)
    pol = "-" if n == 0 else ("classlru" if n >= n_token else "slru")
    groups.append(dict(layers=G.layers, n_slots=n, n_token=n_token, policy=pol,
                       sim=tune.ClassLRU(G.layers, ne, n) if pol == "classlru" else None,
                       calls=0, hits=0, misses=0, d_sim=0, d_slru=0, d_classlru=0, ref=0))
    for il in G.layers:
        gof[il] = ig


def read(path):
    with open(path) as f:
        return [(int(r["call"]), int(r["layer"]), r["ids"], int(r["n_hit"]), int(r["n_miss"])) for r in csv.DictReader(f)]


hy = read(args.hybrid)
refs = {}
bad = 0
for name, path in (("slru", args.slru), ("classlru", args.classlru)):
    if path:
        refs[name] = read(path)
        same = len(refs[name]) == len(hy) and all(a[:3] == b[:3] for a, b in zip(hy, refs[name]))
        print("%s trace: %d calls, same selections as the hybrid trace: %s" % (name, len(refs[name]), "yes" if same else "NO"))
        if not same:
            bad += 1
            del refs[name]

for k, (call, il, ids, h, m) in enumerate(hy):
    g = groups[gof[il]]
    if g["policy"] == "-":
        continue
    g["calls"] += 1; g["hits"] += h; g["misses"] += m
    if g["policy"] == "classlru":
        sel = [int(x) for x in ids.split()]
        if min(len(sel), ne) <= g["n_slots"]:
            nf, _ = g["sim"].plan(il, sel, 8, 0, lambda n: 0)
            if (len(set(sel)) - nf, nf) != (h, m):
                g["d_sim"] += 1
    ref = refs.get(g["policy"])
    if ref is not None:
        g["ref"] += 1
        if ref[k][3:] != (h, m):
            g["d_" + g["policy"]] += 1

print("%d MiB, %d calls" % (args.mib, len(hy)))
for g in groups:
    if g["policy"] == "-":
        print("  %2d layers:   0 slots, not cached" % len(g["layers"]))
        continue
    print("  %2d layers: %4d slots for %3d experts per token -> %-8s calls %6d hits %6d misses %6d"
          % (len(g["layers"]), g["n_slots"], g["n_token"], g["policy"], g["calls"], g["hits"], g["misses"]), end="")
    if g["policy"] == "classlru":
        print(", differ from the ClassLRU replay: %d" % g["d_sim"], end="")
        bad += g["d_sim"] > 0
    if g["ref"]:
        d = g["d_" + g["policy"]]
        print(", from the %s trace: %d of %d" % (g["policy"], d, g["ref"]), end="")
        bad += d > 0
    elif g["policy"] == "slru":
        print(", no slru trace to compare", end="")
    print()
print("RESULT", "EXACT" if bad == 0 else "DIFFER")
sys.exit(1 if bad else 0)
