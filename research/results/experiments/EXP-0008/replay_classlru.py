"""EXP-0008: replay a hardware selection trace (LLAMA_MOE_CACHE_TRACE) through moe-cache-tune.py's ClassLRU port
and compare every call's hits and misses with what the cache recorded.

    python replay_classlru.py scripts/moe-cache-tune.py moe-bench/layout-qwen35moe-35b-a3b-ud-q4kxl.json trace.csv MIB

Prints the totals of both and the first calls that differ. Exit code 1 if any call differs.
"""
import csv, importlib.util, json, sys

tune_path, layout_path, trace_path, mib = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
spec = importlib.util.spec_from_file_location("tune", tune_path)
tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune)
lay = json.load(open(layout_path))
ne = lay["n_expert"]
tot = sum(sum(g["per_tensor_bytes"]) * ne * len(g["layers"]) for g in lay["groups"])
groups, caches, gof = [], [], {}
for ig, g in enumerate(lay["groups"]):
    G = tune.Group()
    G.n_expert = ne; G.layers = g["layers"]; G.split = 1.0; G.split_sum = 1.0
    G.host_bytes = sum(g["per_tensor_bytes"]) * ne * len(g["layers"]); G.dev_host_bytes = tot
    G.alignment = 256; G.nb2 = g["per_tensor_bytes"]; G.expert_bytes = sum(g["per_tensor_bytes"])
    groups.append(G)
    n = tune.n_slots_of(G, mib, 0, 8)
    caches.append(tune.ClassLRU(G.layers, ne, n) if n > 0 else None)
    for il in G.layers:
        gof[il] = ig

hw = [0, 0]
sim = [0, 0]
diff = []
with open(trace_path) as f:
    for r in csv.DictReader(f):
        il, ids = int(r["layer"]), [int(x) for x in r["ids"].split()]
        h, m = int(r["n_hit"]), int(r["n_miss"])
        hw[0] += h; hw[1] += m
        c = caches[gof[il]]
        if c is None or min(len(ids), ne) > c.n_slots:
            continue
        nf, _ = c.plan(il, ids, 8, 0, lambda n: 0)
        sh, sm = len(set(ids)) - nf, nf
        sim[0] += sh; sim[1] += sm
        if (sh, sm) != (h, m):
            diff.append((int(r["call"]), il, h, m, sh, sm))

print("slots %s" % [c.n_slots if c else 0 for c in caches])
print("hardware hits %d misses %d, replay hits %d misses %d" % (hw[0], hw[1], sim[0], sim[1]))
print("%d calls differ" % len(diff))
for d in diff[:10]:
    print("  call %d layer %d: hardware %d/%d, replay %d/%d" % d)
sys.exit(1 if diff else 0)
