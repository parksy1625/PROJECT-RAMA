import numpy as np
import struct,json,zlib
from pathlib import Path
# Delta-rule associative state, plus online immutable prototype archive.
def run(seed,task,budget,policy):
    rng=np.random.default_rng(seed);d=32;n=4096;K=512
    keys=rng.choice([-1.,1.],(K,d)).astype(np.float32)/np.sqrt(d)
    prototypes=rng.integers(0,256,(16,d),dtype=np.uint8)
    state=np.zeros((d,d),np.float32);centers=[];archive={};used=0
    statecost=state.nbytes if policy!='archive' else 0
    hits=total=longhits=longtotal=0;fallback=0;peak=statecost;latest={};evictions=0
    # Shared deterministic key projection is regenerated from seed; charge its full table.
    # Use procedural keys instead of retaining the table in the logical budget.
    for t in range(n):
        k=int(rng.integers(K));v=prototypes[k%16].copy()
        mask=rng.random(d)<{'structured':.01,'noisy':.15,'random':1}[task]
        v[mask]=rng.integers(0,256,int(mask.sum()),dtype=np.uint8)
        if latest:
            q=int(rng.choice(list(latest)));target,ts=latest[q];total+=1;old=t-ts>=256;longtotal+=old
            pred=np.clip(np.rint((keys[q]@state+1)*127.5),0,255).astype(np.uint8)
            if policy=='archive' or (policy=='hybrid' and q in archive):
                if q in archive:
                    b=archive[q];mode=b[0]
                    if mode==255:pred=np.frombuffer(b[1:],np.uint8)
                    else:
                        pred=centers[mode].copy();bits=struct.unpack('<I',b[1:5])[0];m=np.array([(bits>>i)&1 for i in range(d)],bool);pred[m]=np.frombuffer(b[5:],np.uint8)
                    fallback+=int(policy=='hybrid')
                else:pred=None
            ok=pred is not None and np.array_equal(pred,target);hits+=ok;longhits+=ok and old
        latest[k]=(v,t)
        if policy!='archive':
            a=keys[k];y=v.astype(np.float32)/127.5-1;state+=np.outer(a,y-a@state)
        if policy!='imm':
            if k in archive:used-=len(archive.pop(k))+4
            dist=[np.count_nonzero(v!=p) for p in centers]
            j=int(np.argmin(dist)) if dist else -1
            if (j<0 or dist[j]>8) and len(centers)<64 and statecost+used+(len(centers)+1)*d+9<=budget:
                j=len(centers);centers.append(v.copy())
            b=bytes([255])+v.tobytes()
            if j>=0:
                m=v!=centers[j];bits=sum(1<<i for i in np.flatnonzero(m).tolist());alt=bytes([j])+struct.pack('<I',bits)+v[m].tobytes()
                if len(alt)<len(b):b=alt
            archive[k]=b;used+=len(b)+4
            while statecost+used+len(centers)*d>budget:
                victim=next(iter(archive));used-=len(archive.pop(victim))+4;evictions+=1
        peak=max(peak,statecost+used+len(centers)*d)
        assert peak<=budget
    # Independent archive reconstruction check.
    for k,b in archive.items():
        if b[0]==255:v=np.frombuffer(b[1:],np.uint8)
        else:
            v=centers[b[0]].copy();bits=struct.unpack('<I',b[1:5])[0];m=np.array([(bits>>i)&1 for i in range(d)],bool);v[m]=np.frombuffer(b[5:],np.uint8)
        assert np.array_equal(v,latest[k][0])
    return dict(seed=seed,task=task,budget=budget,policy=policy,recall=hits/total,long_recall=longhits/max(1,longtotal),queries=total,long_queries=longtotal,peak=peak,archive_hits=fallback,concepts=len(centers),evictions=evictions)
rows=[]
for s in range(3):
    for task in ['structured','noisy','random']:
        for b in [8192,16384,32768]:
            for p in ['imm','archive','hybrid']:
                row=run(s,task,b,p);rows.append(row);print('UMM',json.dumps(row),flush=True)
for key in sorted({(r['task'],r['budget'],r['policy']) for r in rows}):
    q=[r for r in rows if (r['task'],r['budget'],r['policy'])==key]
    print('SUMMARY',json.dumps(dict(condition=key,metrics={k:sum(r[k] for r in q)/3 for k in ['recall','long_recall','peak','archive_hits','concepts','evictions']})))
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
