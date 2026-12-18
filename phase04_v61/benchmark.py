import argparse,json,time,zlib,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);p.add_argument('--width',type=int,required=True);a=p.parse_args()
rng=np.random.default_rng(a.seed)
# Explicitly count all persistent bytes, including codebooks and exception locations.
def encode(x,k):
    n,d=x.shape
    centers=x[rng.choice(n,1)].copy()
    dist=(x!=centers[0]).sum(1)
    for _ in range(1,k):
        prob=dist.astype(float)**2
        j=rng.choice(n,p=prob/prob.sum()) if prob.sum() else rng.integers(n)
        centers=np.concatenate([centers,x[j:j+1]])
        dist=np.minimum(dist,(x!=x[j]).sum(1))
    for _ in range(12):
        labels=np.concatenate([((z[:,None,:]!=centers[None,:,:]).sum(2)).argmin(1) for z in np.array_split(x,max(1,n//256))])
        for j in range(k):
            v=x[labels==j]
            if len(v):centers[j]=np.array([np.bincount(v[:,i],minlength=256).argmax() for i in range(d)],dtype=np.uint8)
    labels=np.concatenate([((z[:,None,:]!=centers[None,:,:]).sum(2)).argmin(1) for z in np.array_split(x,max(1,n//256))])
    pred=centers[labels];mask=x!=pred
    # Hierarchical prototype dictionary: each child chooses an earlier parent.
    dictionary=bytearray(centers[0].tobytes())
    for j in range(1,k):
        parent=int((centers[:j]!=centers[j]).sum(1).argmin())
        pos=np.flatnonzero(centers[parent]!=centers[j])
        sparse=bytes([parent,len(pos)])+pos.astype(np.uint8).tobytes()+centers[j,pos].tobytes()
        full=centers[j].tobytes()
        dictionary.extend(b'S'+sparse if len(sparse)<len(full) else b'R'+full)
    ids=labels.astype(np.uint8).tobytes()
    # Global sparse delta offsets, bitmap, and per-record sparse alternatives.
    positions=np.flatnonzero(mask.ravel())
    gaps=np.diff(positions,prepend=-1)
    def varint(v):
        b=bytearray()
        while v>=128:b.append((v&127)|128);v>>=7
        b.append(v);return b
    sparse=b''.join(varint(int(g)) for g in gaps)+x[mask].tobytes()
    bitmap=np.packbits(mask.ravel()).tobytes()+x[mask].tobytes()
    counts=mask.sum(1).astype(np.uint8).tobytes()
    local=counts+np.nonzero(mask)[1].astype(np.uint8).tobytes()+x[mask].tobytes()
    # Entropy coding is optional for each independently decodable section.
    def section(b):
        z=zlib.compress(b,9)
        v=b'Z'+z if len(z)<len(b) else b'R'+b
        return struct.pack('<I',len(v))+v
    candidates=[b'H'+struct.pack('<IIII',n,d,k,len(positions))+bytes([i])+section(bytes(dictionary))+section(ids)+section(v) for i,v in enumerate([bitmap,sparse,local])]
    blob=min(candidates+[b'R'+struct.pack('<II',n,d)+x.tobytes()],key=len)
    return blob,float((~mask).mean())
def decode(blob):
    if blob[:1]==b'R':
        n,d=struct.unpack('<II',blob[1:9]);return np.frombuffer(blob[9:],dtype=np.uint8).reshape(n,d)
    assert blob[:1]==b'H'
    n,d,k,m=struct.unpack('<IIII',blob[1:17]);mode=blob[17];off=18
    def section():
        nonlocal off
        size=struct.unpack('<I',blob[off:off+4])[0];off+=4
        v=blob[off:off+size];off+=size
        return zlib.decompress(v[1:]) if v[:1]==b'Z' else v[1:]
    dictionary,ids,res=section(),section(),section()
    c=np.empty((k,d),dtype=np.uint8);c[0]=np.frombuffer(dictionary[:d],dtype=np.uint8);o=d
    for j in range(1,k):
        tag=dictionary[o:o+1];o+=1
        if tag==b'R':c[j]=np.frombuffer(dictionary[o:o+d],dtype=np.uint8);o+=d
        else:
            parent,count=dictionary[o:o+2];o+=2;c[j]=c[parent]
            pos=np.frombuffer(dictionary[o:o+count],dtype=np.uint8);o+=count
            c[j,pos]=np.frombuffer(dictionary[o:o+count],dtype=np.uint8);o+=count
    out=c[np.frombuffer(ids,dtype=np.uint8)].copy()
    if mode==0:
        size=(n*d+7)//8;mask=np.unpackbits(np.frombuffer(res[:size],dtype=np.uint8))[:n*d].astype(bool)
        out.ravel()[mask]=np.frombuffer(res[size:],dtype=np.uint8)
    elif mode==1:
        pos=[];v=0;shift=0;last=-1;o=0
        while len(pos)<m:
            b=res[o];o+=1;v|=(b&127)<<shift
            if b&128:shift+=7
            else:last+=v;pos.append(last);v=shift=0
        out.ravel()[np.array(pos,dtype=np.int64)]=np.frombuffer(res[o:],dtype=np.uint8)
    else:
        counts=np.frombuffer(res[:n],dtype=np.uint8);rr=np.repeat(np.arange(n),counts)
        cc=np.frombuffer(res[n:n+m],dtype=np.uint8);out[rr,cc]=np.frombuffer(res[n+m:],dtype=np.uint8)
    return out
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
        stored=len(blob)
        row=dict(seed=a.seed,task=a.task,width=d,n=n,k=k,raw_bytes=len(raw)+9,hmc_bytes=stored,unfallback_bytes=len(blob),zlib_bytes=len(z)+1,prediction_accuracy=acc,exact=True,seconds=elapsed,ratio=(len(raw)+9)/stored)
        rows.append(row);print('HMC',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
