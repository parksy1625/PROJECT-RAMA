import random,struct,json,collections
from pathlib import Path
def run(seed,n,budget,task,policy):
    rng=random.Random(seed);K=4096;centers=[];archive=collections.OrderedDict();hot=collections.OrderedDict();latest={};used=0;hits=total=oldhits=oldtotal=0;peak=0;changes=0
    truth=[rng.randbytes(32) for _ in range(32)]
    cap=0 if policy=='archive' else budget//8
    def decode(b):
        if b[0]==255:return b[1:]
        v=bytearray(centers[b[0]]);mask=int.from_bytes(b[1:5],'little');j=5
        for i in range(32):
            if mask>>i&1:v[i]=b[j];j+=1
        return bytes(v)
    def store(k,v):
        nonlocal used
        if k in archive:used-=len(archive.pop(k))+4
        b=bytes([255])+v
        if True:
            # Candidate search uses observed values only, not generator labels.
            best=min(range(len(centers)),key=lambda i:sum(a!=b for a,b in zip(v,centers[i]))) if centers else -1
            if (best<0 or sum(a!=b for a,b in zip(v,centers[best]))>8) and len(centers)<32 and (len(centers)+1)*32<budget//4:
                best=len(centers);centers.append(v)
            if best>=0:
                diff=[i for i in range(32) if v[i]!=centers[best][i]]
                alt=bytes([best])+sum(1<<i for i in diff).to_bytes(4,'little')+bytes(v[i] for i in diff)
                if len(alt)<len(b):b=alt
        archive[k]=b;used+=len(b)+4
    recent_hits=recent_total=0
    for t in range(n):
        k=rng.randrange(K);v=truth[k%32]
        if task=='random':v=rng.randbytes(32)
        elif task=='noisy':
            v=bytes(rng.randrange(256) if rng.random()<.15 else a for a in v)
        if t:
            q=rng.randrange(K) if rng.random()<.5 else (k-1)%K
            if q in latest:
                target,ts=latest[q];old=t-ts>=1024;total+=1;oldtotal+=old
                pred=hot.get(q)
                if pred is None and q in archive:pred=decode(archive[q])
                ok=pred==target;hits+=ok;oldhits+=ok and old
                recent_total+=1;recent_hits+=q in hot
        latest[k]=(v,t)
        if k in archive:used-=len(archive.pop(k))+4
        hot.pop(k,None)
        if cap>=36:hot[k]=v
        else:store(k,v)
        if policy=='adaptive' and (t+1)%1024==0:
            newcap=budget//4 if recent_hits/max(1,recent_total)>.15 else 0
            if newcap!=cap:changes+=1
            cap=newcap;recent_hits=recent_total=0
        while len(hot)*36>cap:
            a,b=hot.popitem(last=False);store(a,b)
        while used+len(hot)*36+len(centers)*32>budget:
            a,b=archive.popitem(last=False);used-=len(b)+4
        peak=max(peak,used+len(hot)*36+len(centers)*32)
        assert peak<=budget
    assert not set(hot)&set(archive)
    for k,v in hot.items():assert v==latest[k][0]
    for k,b in archive.items():assert decode(b)==latest[k][0]
    return dict(seed=seed,n=n,budget=budget,task=task,policy=policy,recall=hits/max(1,total),old_recall=oldhits/max(1,oldtotal),queries=total,peak=peak,changes=changes,retained=len(hot)+len(archive))
rows=[]
import argparse
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);p.add_argument('--n',type=int,required=True);a=p.parse_args()
for b in [8192,32768,65536]:
    for policy in ['archive','fixed','adaptive']:
        row=run(a.seed,a.n,b,a.task,policy);rows.append(row);print('ADM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
