import argparse,json,time,zlib,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
rng=np.random.default_rng(a.seed)
V=4096
# Sparse, non-contiguous 32-bit keys, with observable feature vectors.
keys=rng.choice(2**31,V,replace=False).astype(np.uint32)
features=rng.integers(0,2,(V,16),dtype=np.uint8)
latent=rng.integers(0,2,16)
base=((features@latent)%2*32+features[:,:5]@(2**np.arange(5))).astype(np.uint8)
def pack6(v):return np.packbits(((v[:,None]>>np.arange(6))&1).astype(np.uint8)).tobytes()
def unpack6(b,n):return (np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:n*6].reshape(n,6)@(2**np.arange(6))).astype(np.uint8)
def records(k,v):return np.column_stack((k,v)).astype('<u4').tobytes()
def sparse(k,v):return k.astype('<u4').tobytes()+v.tobytes()
def decode_sparse(b):
    n=len(b)//5
    return np.frombuffer(b[:4*n],dtype='<u4'),np.frombuffer(b[4*n:],dtype=np.uint8)
def fit(x,y):
    # Learn a linear binary predictor for each of six output bits, no oracle group IDs.
    X=np.column_stack((np.ones(len(x)),x)).astype(float)
    Y=((y[:,None]>>np.arange(6))&1).astype(float)
    return np.linalg.lstsq(X,Y,rcond=None)[0].astype('<f4')
def predict(x,w):
    return ((np.column_stack((np.ones(len(x)),x))@w>=.5)@(2**np.arange(6))).astype(np.uint8)
rows=[]
for n in [1024,4096,65536]:
    ix=rng.integers(V,size=n)
    vals=base[ix].copy()
    if a.task=='random':vals=rng.integers(64,size=n,dtype=np.uint8)
    elif a.task=='noisy':
        mask=rng.random(n)<.1;vals[mask]=rng.integers(64,size=mask.sum(),dtype=np.uint8)
    latest={}
    for i,v in zip(ix,vals):latest[int(i)]=int(v)
    ids=np.array(sorted(latest),dtype=int);k=keys[ids];v=np.array([latest[i] for i in ids],dtype=np.uint8)
    # Fit on first half of stream only; latest state used for residuals.
    cut=n//2;w=fit(features[ix[:cut]],vals[:cut]);pred=predict(features[ids],w)
    for budget in [1024,2048,4096,8192,16384]:
        for kind in ['direct_sparse','hash','bitpack','zlib','concept','umc']:
            t=time.perf_counter();out=np.full(len(ids),255,dtype=np.uint8)
            if kind=='direct_sparse':
                m=min(len(k),budget//5);blob=sparse(k[-m:],v[-m:]);kk,vv=decode_sparse(blob);lookup=dict(zip(kk.tolist(),vv.tolist()));out=np.array([lookup.get(int(x),255) for x in k],dtype=np.uint8)
            elif kind=='hash':
                cap=budget//5;hk=np.full(cap,2**32-1,dtype='<u4');hv=np.full(cap,255,dtype=np.uint8)
                for x,y in zip(k,v):j=int(x)%cap;hk[j]=x;hv[j]=y
                blob=hk.tobytes()+hv.tobytes();j=k%cap;out=np.where(hk[j]==k,hv[j],255).astype(np.uint8)
            elif kind in ['bitpack','zlib']:
                # Prefix subset, keys explicitly stored; search largest fitting prefix.
                def encode(m):
                    raw=k[:m].astype('<u4').tobytes()+pack6(v[:m])
                    return struct.pack('<I',m)+(zlib.compress(raw) if kind=='zlib' else raw)
                lo,hi=0,len(k)
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if len(encode(mid))<=budget:lo=mid
                    else:hi=mid-1
                blob=encode(lo);m=struct.unpack('<I',blob[:4])[0];raw=zlib.decompress(blob[4:]) if kind=='zlib' else blob[4:]
                kk=np.frombuffer(raw[:4*m],dtype='<u4');vv=unpack6(raw[4*m:],m);assert np.array_equal(kk,k[:m]);out[:m]=vv
            else:
                # Model bytes plus sparse residuals. UMC selects exact vs predictor by estimated reconstruction on stored records.
                err=np.flatnonzero(pred!=v);m=min(len(err),max(0,(budget-w.nbytes-1)//5));sel=err[:m]
                modelblob=b'M'+w.tobytes()+sparse(k[sel],v[sel])
                exactm=min(len(k),(budget-1)//5);exactblob=b'E'+sparse(k[:exactm],v[:exactm])
                blob=exactblob if kind=='umc' and exactm>(pred==v).sum()+m else modelblob
                if blob[:1]==b'M':
                    ww=np.frombuffer(blob[1:1+w.nbytes],dtype='<f4').reshape(w.shape);out=predict(features[ids],ww);kk,vv=decode_sparse(blob[1+w.nbytes:])
                else:kk,vv=decode_sparse(blob[1:])
                lookup=dict(zip(kk.tolist(),vv.tolist()))
                out=np.array([lookup.get(int(x),int(y)) for x,y in zip(k,out)],dtype=np.uint8)
            assert len(blob)<=budget
            rows.append(dict(kind=kind,task=a.task,seed=a.seed,length=n,budget=budget,accuracy=float((out==v).mean()),ms=(time.perf_counter()-t)*1000,logical_state_bytes=len(blob),seen=len(ids)))
            print('UMC',json.dumps(rows[-1]),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
