import argparse,json,time,zlib,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);p.add_argument('--width',type=int,required=True);a=p.parse_args()
rng=np.random.default_rng(a.seed)
# Explicitly count all persistent bytes, including codebooks and exception locations.
def encode(x,k):
    n,d=x.shape
    centers=x[rng.choice(n,k,replace=False)].copy()
    for _ in range(12):
        labels=np.concatenate([((z[:,None,:]!=centers[None,:,:]).sum(2)).argmin(1) for z in np.array_split(x,max(1,n//256))])
        for j in range(k):
            v=x[labels==j]
            if len(v):centers[j]=np.array([np.bincount(v[:,i],minlength=256).argmax() for i in range(d)],dtype=np.uint8)
    labels=np.concatenate([((z[:,None,:]!=centers[None,:,:]).sum(2)).argmin(1) for z in np.array_split(x,max(1,n//256))])
    pred=centers[labels];mask=x!=pred
    ids=labels.astype(np.uint8).tobytes()
    residual=np.packbits(mask.ravel()).tobytes()+x[mask].tobytes()
    body=centers.tobytes()+ids+residual
    return struct.pack('<4sIII',b'HMC1',n,d,k)+body, float((~mask).mean())
def decode(blob):
    magic,n,d,k=struct.unpack('<4sIII',blob[:16]);assert magic==b'HMC1'
    c=np.frombuffer(blob,dtype=np.uint8,count=k*d,offset=16).reshape(k,d)
    ids=np.frombuffer(blob,dtype=np.uint8,count=n,offset=16+k*d)
    off=16+k*d+n;size=(n*d+7)//8
    mask=np.unpackbits(np.frombuffer(blob[off:off+size],dtype=np.uint8))[:n*d].astype(bool).reshape(n,d)
    out=c[ids].copy();out[mask]=np.frombuffer(blob[off+size:],dtype=np.uint8);return out
rows=[]
for n in [1024,4096,16384]:
    d=a.width
    prototypes=rng.integers(0,256,(16,d),dtype=np.uint8)
    x=prototypes[rng.integers(0,16,n)].copy()
    rate={'structured':.01,'noisy':.15,'random':1.}[a.task]
    mask=rng.random(x.shape)<rate;x[mask]=rng.integers(0,256,int(mask.sum()),dtype=np.uint8)
    raw=x.tobytes();z=zlib.compress(raw,9)
    for k in [8,16,32,64]:
        t=time.perf_counter();blob,acc=encode(x,k);elapsed=time.perf_counter()-t
        assert np.array_equal(decode(blob),x)
        # Tagged raw fallback, no hidden directory or external prototype.
        stored=min(len(blob)+1,len(raw)+1)
        row=dict(seed=a.seed,task=a.task,width=d,n=n,k=k,raw_bytes=len(raw)+1,hmc_bytes=stored,unfallback_bytes=len(blob)+1,zlib_bytes=len(z)+1,prediction_accuracy=acc,exact=True,seconds=elapsed,ratio=(len(raw)+1)/stored)
        rows.append(row);print('HMC',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
