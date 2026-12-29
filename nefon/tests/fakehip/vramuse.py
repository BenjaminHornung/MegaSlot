#!/usr/bin/env python3
"""vramuse.py regs.tsv prefill=a.tsv,b.tsv decode=c.tsv,...: which VRAM regions are touched only in prefill, only in decode, or in both."""
import sys,re,bisect,collections
regs=[]
for l in open(sys.argv[1]):
    t,p,n=l.rstrip('\n').split('\t'); regs.append((int(p,16),int(n),t))
regs.sort(); starts=[r[0] for r in regs]
def find(a):
    # innermost region that contains a (regions may nest: arena slab > allocation)
    i=bisect.bisect_right(starts,a)-1; best=None
    for k in range(i,max(-1,i-60),-1):
        b,n,t=regs[k]
        if b<=a<b+n and (best is None or n<regs[best][1]): best=k
    return best
use={}
for grp in sys.argv[2:]:
    g,files=grp.split('=')
    s=use.setdefault(g,collections.Counter())
    for f in files.split(','):
        for l in open(f):
            for m in re.finditer(r'\b([RW])0x([0-9a-f]+)\|',l):
                k=find(int(m.group(2),16))
                if k is not None: s[k]+=1
pf,dc=use['prefill'],use['decode']
cls=collections.defaultdict(list)
for k,(b,n,t) in enumerate(regs):
    c=('both' if k in pf and k in dc else 'prefill' if k in pf else 'decode' if k in dc else 'none')
    cls[c].append((n,t))
for c in ('prefill','decode','both','none'):
    v=sorted(cls[c],reverse=True); print(f"== {c}: {sum(n for n,_ in v)/2**20:.1f} MiB in {len(v)} regions")
    agg=collections.Counter()
    for n,t in v: agg[re.sub(r'\d+','#',t)]+=n
    for t,n in agg.most_common(16): print(f"   {n/2**20:9.2f} MiB  {t}")
