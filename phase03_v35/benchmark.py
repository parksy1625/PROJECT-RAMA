import argparse,json,time,zlib,struct,io
from pathlib import Path
import numpy as np
import torch
from torch import nn
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
rng=np.random.default_rng(a.seed);N=4096
keys=rng.choice(2**31,N,replace=False).astype('<u4')
x=rng.integers(0,2,(N,16),dtype=np.uint8)
y=((x[:,0]^x[:,1])*32+x[:,2:7]@(2**np.arange(5))).astype(np.uint8)
if a.task=='random':y=rng.integers(64,size=N,dtype=np.uint8)
elif a.task=='noisy':
    mask=rng.random(N)<.1;y[mask]=rng.integers(64,size=mask.sum(),dtype=np.uint8)
perm=rng.permutation(N);train=perm[:3072];test=perm[3072:]
def pack(v,b):
    return np.packbits(((v.reshape(-1,1).astype(np.int64)>>np.arange(b))&1).astype(np.uint8)).tobytes()
def unpack(blob,b,n):
    return (np.unpackbits(np.frombuffer(blob,dtype=np.uint8))[:n*b].reshape(n,b)@(2**np.arange(b))).astype(np.uint8)
def model(kind):
    return nn.Sequential(nn.Linear(16,6)) if kind=='linear' else nn.Sequential(nn.Linear(16,32),nn.Tanh(),nn.Linear(32,6))
X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(((y[:,None]>>np.arange(6))&1),dtype=torch.float32)
rows=[]
# All codecs include the same key and feature directory.
directory=keys.tobytes()+np.packbits(x).tobytes()
for kind in ['raw','zlib','linear','mlp']:
    t=time.perf_counter()
    if kind in ['linear','mlp']:
        m=model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.01)
        for step in range(600):
            ids=rng.choice(train,128);loss=nn.functional.binary_cross_entropy_with_logits(m(X[ids]),Y[ids]);opt.zero_grad();loss.backward();opt.step()
    train_ms=(time.perf_counter()-t)*1000
    for bits in ([1,2,4,8] if kind in ['linear','mlp'] else [8]):
        t=time.perf_counter()
        if kind in ['raw','zlib']:
            payload=directory+pack(y,6);blob=zlib.compress(payload) if kind=='zlib' else payload
            enc_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
            raw=zlib.decompress(blob) if kind=='zlib' else blob
            kk=np.frombuffer(raw[:4*N],dtype='<u4');xx=np.unpackbits(np.frombuffer(raw[4*N:6*N],dtype=np.uint8)).reshape(N,16)
            pred=unpack(raw[6*N:],6,N);out=pred.copy();model_bytes=0;residual_bytes=0
        else:
            # Quantized model parameters, not latent concept codes.
            chunks=[]
            for p0 in m.parameters():
                v=p0.detach().numpy().flatten();scale=max(float(np.max(np.abs(v))),1e-8)
                levels=2**bits-1;q=np.rint((v/scale+1)*levels/2).clip(0,levels).astype(np.uint8)
                chunks.append(struct.pack('<f',scale)+pack(q,bits))
            weights=b''.join(chunks);model_bytes=len(weights)
            def restore(w):
                mm=model(kind);pos=0
                with torch.no_grad():
                    for p0 in mm.parameters():
                        n=p0.numel();size=(n*bits+7)//8;scale=struct.unpack('<f',w[pos:pos+4])[0];q=unpack(w[pos+4:pos+4+size],bits,n)
                        p0.copy_(torch.tensor((q.astype(np.float32)*2/(2**bits-1)-1)*scale).reshape(p0.shape));pos+=4+size
                assert pos==len(w)
                return mm
            def predict(mm,xx):
                with torch.no_grad():return ((mm(torch.tensor(xx,dtype=torch.float32))>=0).numpy()@(2**np.arange(6))).astype(np.uint8)
            pred=predict(restore(weights),x);err=np.flatnonzero(pred!=y)
            residual=err.astype('<u2').tobytes()+pack(y[err],6);residual_bytes=len(residual)
            blob=struct.pack('<II',len(weights),len(err))+directory+weights+residual
            enc_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
            nw,ne=struct.unpack('<II',blob[:8]);raw=blob[8:];kk=np.frombuffer(raw[:4*N],dtype='<u4');xx=np.unpackbits(np.frombuffer(raw[4*N:6*N],dtype=np.uint8)).reshape(N,16)
            pred=predict(restore(raw[6*N:6*N+nw]),xx);rr=raw[6*N+nw:];idx=np.frombuffer(rr[:2*ne],dtype='<u2');out=pred.copy();out[idx]=unpack(rr[2*ne:],6,ne)
        assert np.array_equal(kk,keys) and np.array_equal(xx,x) and np.array_equal(out,y)
        rows.append(dict(kind=kind,task=a.task,seed=a.seed,bits=bits,accuracy=float((pred==y).mean()),heldout=float((pred[test]==y[test]).mean()) if kind in ['linear','mlp'] else None,exact=float((out==y).mean()),bytes=len(blob),model_bytes=model_bytes,residual_bytes=residual_bytes,train_ms=train_ms,encode_ms=enc_ms,decode_ms=(time.perf_counter()-t)*1000))
        print('NCM',json.dumps(rows[-1]),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
