import sqlite3, sys, collections
db = sys.argv[1]; k0=int(sys.argv[2]); k1=int(sys.argv[3])
c = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
lg = c.execute('select end from CUPTI_ACTIVITY_KIND_MEMCPY where bytes=993280 and copyKind=2 order by end').fetchall()
lo, hi = lg[k0-1][0], lg[k1][0]; nt=k1-k0+1
m = c.execute('select start,end,bytes,copyKind,srcKind,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where end>? and start<? order by start', (lo,hi)).fetchall()
rt = {r[0]:r[1] for r in c.execute('select correlationId,end from CUPTI_ACTIVITY_KIND_RUNTIME where end>? and start<?', (lo,hi))}
g = c.execute('select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where end>? and start<? order by start', (lo,hi)).fetchall()
ev = sorted([(s,e,'m',b,k,sk,cid) for s,e,b,k,sk,cid in m] + [(s,e,'g',0,0,0,None) for s,e in g])
sizes=collections.Counter(); gp=collections.defaultdict(list)
for x,y,z in zip(ev,ev[1:],ev[2:]):
    if y[2]=='m' and y[4]==1 and y[3]==1024 and z[2]=='g':
        kind=('pin' if x[5]==1 else 'pgb') if x[2]=='m' else x[2]
        q='queued' if rt.get(y[6],1<<62) < x[1] else 'host-late'
        gp[kind+'->slotmap(%s) '%('pin' if y[5]==1 else 'pgb')+q].append(y[0]-x[1])
        gp['slotmap->graph'].append(z[0]-y[1])
for k,v in gp.items():
    v.sort(); print('%-24s n/token %5.2f mean %6.1f p50 %6.1f us  %.3f ms/token' % (k, len(v)/nt, sum(v)/len(v)/1e3, v[len(v)//2]/1e3, sum(v)/nt/1e6))
