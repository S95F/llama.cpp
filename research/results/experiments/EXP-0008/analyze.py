"""EXP-0008: per-token wall time and slot-map copy timing of the Nsight traces, warm window k0..k1.

    python analyze.py C:/nsys/exp0008 paged_r1 pinned_r1 pinned_r2 paged_r2 [--k0 387 --k1 1022]

A token ends at its logits read-back (the 993280-byte D2H copy). slotmap_gap.py and layer_path.py
break the time of the 1 KiB slot-map uploads and of the per-layer id read-back path down.
"""
import argparse, hashlib, os, sqlite3, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument('cap')
ap.add_argument('tags', nargs='+')
ap.add_argument('--k0', type=int, default=387)
ap.add_argument('--k1', type=int, default=1022)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))

for tag in a.tags:
    db = os.path.join(a.cap, tag + '.sqlite')
    c = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    names = dict(c.execute('select id, value from StringIds'))
    streams = {'stdout': '', 'stderr': ''}
    for fid, cid in c.execute('select filenameId, contentId from ProcessStreams'):
        for k in streams:
            if k in names.get(fid, ''):
                streams[k] += names.get(cid, '')
    with open(os.path.join(a.cap, 'log_%s.txt' % tag), 'w', encoding='utf-8') as f:
        f.write(streams['stderr'])
    with open(os.path.join(a.cap, 'out_%s.txt' % tag), 'w', encoding='utf-8') as f:
        f.write(streams['stdout'])
    ends = [r[0] for r in c.execute('select end from CUPTI_ACTIVITY_KIND_MEMCPY where bytes=993280 and copyKind=2 order by end')]
    lo, hi = ends[a.k0 - 1], ends[a.k1]
    nt = a.k1 - a.k0 + 1
    sm = c.execute('select start,end,srcKind from CUPTI_ACTIVITY_KIND_MEMCPY where bytes=1024 and copyKind=1 and end>? and start<?', (lo, hi)).fetchall()
    dur = sorted(e - s for s, e, _ in sm)
    pinned = sum(1 for _, _, k in sm if k == 1)
    print('== %s: %d tokens in the trace, window %d..%d' % (tag, len(ends), a.k0, a.k1))
    for line in streams['stderr'].splitlines():
        if any(k in line for k in ('slot maps in', 'ubatch <= 8', 'large batches', 'registered', 'prompt eval time', ' eval time')):
            print('  ' + line.split(' I ', 1)[-1].strip())
    print('  stdout %d chars, sha256 %s' % (len(streams['stdout']), hashlib.sha256(streams['stdout'].encode()).hexdigest()[:16]))
    print('wall %.3f ms/token (%.2f tok/s)' % ((hi - lo) / nt / 1e6, nt * 1e9 / (hi - lo)))
    print('slot-map uploads %.2f/token, %d of %d from pinned memory, duration p50 %.1f us mean %.1f us' % (
        len(sm) / nt, pinned, len(sm), dur[len(dur) // 2] / 1e3, sum(dur) / len(dur) / 1e3))
    sys.stdout.flush()
    for s in ('slotmap_gap.py', 'layer_path.py'):
        subprocess.run([sys.executable, os.path.join(here, s), db, str(a.k0), str(a.k1)], check=False)
    print()
