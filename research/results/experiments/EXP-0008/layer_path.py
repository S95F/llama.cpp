import sqlite3, sys, collections
db = sys.argv[1]; k0=int(sys.argv[2]); k1=int(sys.argv[3])
c = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
ends = [r[0] for r in c.execute('select end from CUPTI_ACTIVITY_KIND_MEMCPY where bytes=993280 and copyKind=2 order by end')]
lo, hi = ends[k0-1], ends[k1]; nt=k1-k0+1
m = c.execute('select start,end,bytes,copyKind,srcKind from CUPTI_ACTIVITY_KIND_MEMCPY where end>? and start<? order by start', (lo,hi)).fetchall()
g = c.execute('select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where end>? and start<? order by start', (lo,hi)).fetchall()
ev = [(s,e,'d' if k==2 and b<=1024 else ('L' if k==2 else ('h' if k==1 else 'o')),b,sk) for s,e,b,k,sk in m] + [(s,e,'g',0,0) for s,e in g]
ev.sort()
# per layer: graph end -> ids D2H start (gap A), ids D2H duration, D2H end -> first H2D start (gap B), last H2D end -> graph start (gap C)
A=[];D=[];B=[];C=[]; nh=[]
i=0
while i < len(ev):
    if ev[i][2]=='d':
        # previous graph
        j=i-1
        while j>=0 and ev[j][2] not in 'g': j-=1
        if j>=0: A.append(ev[i][0]-ev[j][1])
        D.append(ev[i][1]-ev[i][0])
        k=i+1
        while k<len(ev) and ev[k][2]!='h' and ev[k][2]!='g': k+=1
        if k<len(ev) and ev[k][2]=='h': B.append(ev[k][0]-ev[i][1])
        # next graph
        l=k
        cnt=0
        while l<len(ev) and ev[l][2]!='g':
            if ev[l][2]=='h': cnt+=1
            l+=1
        nh.append(cnt)
        if l<len(ev): 
            p=l-1
            while p>i and ev[p][2]!='h': p-=1
            if p>i: C.append(ev[l][0]-ev[p][1])
        i=k
    else:
        i+=1
def st(a): 
    a=sorted(a); return 'mean %6.1f p50 %6.1f p90 %6.1f us  (%.3f ms/token)' % (sum(a)/len(a)/1e3, a[len(a)//2]/1e3, a[9*len(a)//10]/1e3, sum(a)/nt/1e6)
print('graph end -> ids D2H start  ', st(A))
print('ids D2H duration            ', st(D))
print('ids D2H end -> first H2D    ', st(B))
print('last H2D end -> graph start ', st(C))
print('H2D copies per layer mean %.2f, layers/token %.2f' % (sum(nh)/len(nh), len(nh)/nt))
