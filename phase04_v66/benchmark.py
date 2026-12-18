import numpy as np
import struct,zlib,json
from pathlib import Path
def section(b):
    z=zlib.compress(b,9);v=b'Z'+z if len(z)<len(b) else b'R'+b
    return struct.pack('<I',len(v))+v
def encode(x,centers,ids):
    n,d=x.shape;k=len(centers);pred=centers[ids];mask=x!=pred
    residual=np.packbits(mask.ravel()).tobytes()+x[mask].tobytes()
    delta=(x.astype(np.int16)-pred.astype(np.int16)).astype(np.uint8)
    head=b'C'+struct.pack('<III',n,d,k)+section(centers.tobytes())+section(ids.astype('<u2').tobytes())
    return min([head+b'B'+section(residual),head+b'D'+section(delta.tobytes())],key=len)
def decode(b):
    if b[:1]==b'R':
        n,d=struct.unpack('<II',b[1:9]);return np.frombuffer(b[9:],np.uint8).reshape(n,d)
    n,d,k=struct.unpack('<III',b[1:13]);o=13
    def read():
        nonlocal o
        s=struct.unpack('<I',b[o:o+4])[0];o+=4;v=b[o:o+s];o+=s
        return zlib.decompress(v[1:]) if v[:1]==b'Z' else v[1:]
    centers=np.frombuffer(read(),np.uint8).reshape(k,d);ids=np.frombuffer(read(),'<u2');out=centers[ids].copy();mode=b[o:o+1];o+=1;res=read()
    if mode==b'D':return (out+np.frombuffer(res,np.uint8).reshape(n,d)).astype(np.uint8)
    s=(n*d+7)//8;mask=np.unpackbits(np.frombuffer(res[:s],np.uint8))[:n*d].astype(bool).reshape(n,d);out[mask]=np.frombuffer(res[s:],np.uint8);return out
def discover(x,threshold,merge):
    n,d=x.shape;centers=[];counts=[];hist=[];ids=np.zeros(n,np.int32);merges=0
    for i,row in enumerate(x):
        dist=np.count_nonzero(np.asarray(centers)!=row,axis=1) if centers else np.array([])
        if not centers or (dist.min()>threshold*d and len(centers)<128):
            j=len(centers);centers.append(row.copy());counts.append(0);hist.append(np.zeros((d,256),np.int32))
        else:j=int(dist.argmin())
        ids[i]=j;counts[j]+=1;hist[j][np.arange(d),row]+=1
        if counts[j]&(counts[j]-1)==0:centers[j]=hist[j].argmax(1).astype(np.uint8)
        if merge and (i+1)%512==0:
            a=0
            while a<len(centers):
                b=a+1
                while b<len(centers):
                    if np.count_nonzero(centers[a]!=centers[b])<=max(1,int(d*threshold/2)):
                        hist[a]+=hist[b];counts[a]+=counts[b];centers[a]=hist[a].argmax(1).astype(np.uint8)
                        ids[:i+1][ids[:i+1]==b]=a;ids[:i+1][ids[:i+1]>b]-=1
                        for arr in [centers,counts,hist]:arr.pop(b)
                        merges+=1
                    else:b+=1
                a+=1
    return np.asarray(centers),ids,merges
rows=[]
for seed in range(3):
    for task in ['structured','noisy','drift','random']:
        for n in [2048,8192]:
            rng=np.random.default_rng(seed);d=64;truth=rng.integers(0,256,(32,d),dtype=np.uint8);labels=rng.integers(0,16,n)
            if task=='drift':labels[n//2:]+=16
            x=truth[labels].copy();mask=rng.random(x.shape)<{'structured':.01,'noisy':.15,'drift':.03,'random':1}[task];x[mask]=rng.integers(0,256,int(mask.sum()),dtype=np.uint8)
            raw=b'R'+struct.pack('<II',n,d)+x.tobytes()
            for threshold in [.05,.15,.25,.4]:
                for merge in [False,True]:
                    centers,ids,m=discover(x,threshold,merge);blob=encode(x,centers,ids);assert np.array_equal(decode(blob),x)
                    stored=min([raw,blob],key=len);assert np.array_equal(decode(stored),x)
                    # Purity is diagnostic only; ground-truth labels never enter discovery.
                    purity=sum(np.bincount(labels[ids==j],minlength=32).max() for j in range(len(centers)))/n
                    row=dict(seed=seed,task=task,n=n,threshold=threshold,merge=merge,concepts=len(centers),merges=m,bytes=len(stored),ratio=len(raw)/len(stored),zlib_bytes=len(zlib.compress(x.tobytes(),9))+9,purity=purity,exact=True)
                    rows.append(row);print('MCR',json.dumps(row),flush=True)
assert len(rows)==192
for key in sorted({(r['task'],r['n'],r['threshold'],r['merge']) for r in rows}):
    q=[r for r in rows if (r['task'],r['n'],r['threshold'],r['merge'])==key]
    print('SUMMARY',json.dumps(dict(condition=key,metrics={k:sum(r[k] for r in q)/3 for k in ['concepts','merges','bytes','ratio','zlib_bytes','purity']})))
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
