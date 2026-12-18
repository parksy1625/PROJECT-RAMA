import argparse,json,struct,zlib,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--width',type=int);a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
class N8(nn.Module):
    def __init__(self):
        super().__init__();self.a=nn.Parameter(torch.zeros(()));self.b=nn.Parameter(torch.zeros(()))
    def forward(self,x):
        return torch.nn.functional.silu(x)+self.a.tanh()*x.sin()+self.b.tanh()*x.square()/(1+x.square())
def model(h,d):
    return nn.Linear(8,d) if h==0 else nn.Sequential(nn.Linear(8,h),N8(),nn.Linear(h,d))
def features(ids):
    return torch.from_numpy(((ids[:,None]>>np.arange(8))&1).astype(np.float32))
def section(b):
    z=zlib.compress(b,9);v=b'Z'+z if len(z)<len(b) else b'R'+b
    return struct.pack('<I',len(v))+v
def predict(m,ids):
    with torch.no_grad():return (m(features(ids))*255).round().clamp(0,255).byte().numpy()
def decode(blob):
    if blob[:1]==b'R':
        n,d=struct.unpack('<II',blob[1:9]);return np.frombuffer(blob[9:],dtype=np.uint8).reshape(n,d)
    n,d,h,precision=struct.unpack('<IIII',blob[1:17]);off=17
    def read():
        nonlocal off
        s=struct.unpack('<I',blob[off:off+4])[0];off+=4;v=blob[off:off+s];off+=s
        return zlib.decompress(v[1:]) if v[:1]==b'Z' else v[1:]
    weights,ids,res=read(),read(),read();m=model(h,d);o=0
    with torch.no_grad():
        for p in m.parameters():
            s=p.numel()
            if precision==8:
                scale=struct.unpack('<f',weights[o:o+4])[0];o+=4
                v=np.frombuffer(weights,dtype=np.int8,count=s,offset=o).astype(np.float32)*scale;o+=s
            else:
                dt='<f2' if precision==16 else '<f4';v=np.frombuffer(weights,dtype=dt,count=s,offset=o).astype(np.float32);o+=s*(precision//8)
            p.copy_(torch.from_numpy(v).reshape(p.shape))
    out=predict(m,np.frombuffer(ids,dtype=np.uint8))
    if res[:1]==b'D':
        # Modular signed difference, zigzag coded into a single byte.
        zz=np.frombuffer(res[1:],dtype=np.uint8).astype(np.int16).reshape(n,d)
        delta=(zz//2)*np.where(zz%2==0,1,-1)-(zz%2)
        return ((out.astype(np.int16)+delta)%256).astype(np.uint8)
    size=(n*d+7)//8
    mask=np.unpackbits(np.frombuffer(res[1:1+size],dtype=np.uint8))[:n*d].astype(bool).reshape(n,d)
    out[mask]=np.frombuffer(res[1+size:],dtype=np.uint8);return out
rows=[]
for n in [1024,4096,16384]:
    d=a.width;ids=rng.integers(0,256,n,dtype=np.uint8)
    # Known concept IDs are side information and counted in the archive.
    bits=((np.arange(256)[:,None]>>np.arange(8))&1)
    if a.task=='random': table=rng.integers(0,256,(256,d),dtype=np.uint8)
    else:
        table=np.clip(128+(bits-.5)@rng.integers(-24,25,(8,d)),0,255).round().astype(np.uint8)
    x=table[ids].copy();rate={'structured':.01,'noisy':.15,'random':1.}[a.task]
    mask=rng.random(x.shape)<rate;x[mask]=rng.integers(0,256,int(mask.sum()),dtype=np.uint8)
    train=np.flatnonzero((ids%4)!=0);test=np.flatnonzero((ids%4)==0)
    assert len(train) and len(test)
    for h in [0,8,16,32]:
        t=time.perf_counter();m=model(h,d);opt=torch.optim.Adam(m.parameters(),lr=.01)
        f=features(ids);y=torch.from_numpy(x.astype(np.float32)/255)
        for step in range(1500):
            ix=rng.choice(train,128,replace=True);err=(m(f[ix])-y[ix])*255;loss=torch.log1p(err.abs()).mean();opt.zero_grad();loss.backward();opt.step()
        original=[p.detach().clone() for p in m.parameters()]
        raw=b'R'+struct.pack('<II',n,d)+x.tobytes()
        variants=[]
        for precision in [32,16,8]:
            chunks=[]
            with torch.no_grad():
                for p,v in zip(m.parameters(),original):
                    arr=v.numpy()
                    if precision==8:
                        scale=max(float(np.abs(arr).max())/127,1e-12);scale=struct.unpack('<f',struct.pack('<f',scale))[0]
                        q=np.clip(np.round(arr/scale),-127,127).astype(np.int8)
                        chunks.append(struct.pack('<f',scale)+q.tobytes());restored=q.astype(np.float32)*scale
                    else:
                        q=arr.astype('<f2' if precision==16 else '<f4');chunks.append(q.tobytes());restored=q.astype(np.float32)
                    p.copy_(torch.from_numpy(np.asarray(restored,dtype=np.float32)).reshape(p.shape))
            weights=b''.join(chunks);pred=predict(m,ids);mask=x!=pred
            delta=((x.astype(np.int16)-pred.astype(np.int16)+128)%256)-128
            zz=np.where(delta>=0,2*delta,-2*delta-1).astype(np.uint8)
            residuals=[b'D'+zz.tobytes(),b'B'+np.packbits(mask.ravel()).tobytes()+x[mask].tobytes()]
            blobs=[b'N'+struct.pack('<IIII',n,d,h,precision)+section(weights)+section(ids.tobytes())+section(v) for v in residuals]
            for blob in blobs:assert np.array_equal(decode(blob),x)
            blob=min(blobs,key=len);stored=min([blob,raw],key=len);assert np.array_equal(decode(stored),x)
            variants.append((precision,weights,pred,mask,blob,stored,len(blobs[0]),len(blobs[1])))
        # Direct prototype baseline, learned only from training IDs; unseen IDs predict zero.
        tab=np.zeros((256,d),dtype=np.uint8)
        for key in np.unique(ids[train]):
            v=x[train[ids[train]==key]];tab[key]=np.array([np.bincount(v[:,j],minlength=256).argmax() for j in range(d)],dtype=np.uint8)
        pm=x!=tab[ids];base=13+len(section(tab.tobytes()))+len(section(ids.tobytes()))+len(section(np.packbits(pm.ravel()).tobytes()+x[pm].tobytes()))
        for precision,weights,pred,mask,blob,stored,delta_bytes,bitmap_bytes in variants:
            row=dict(seed=a.seed,task=a.task,width=d,n=n,k=h,precision=precision,delta_bytes=delta_bytes,bitmap_bytes=bitmap_bytes,raw_bytes=len(raw),hmc_bytes=len(stored),zlib_bytes=len(zlib.compress(x.tobytes(),9))+9,prediction_accuracy=float((~mask).mean()),heldout_accuracy=float((~mask[test]).mean()),heldout_mae=float(np.abs(pred[test].astype(float)-x[test]).mean()),model_bytes=len(weights),neural_bytes=len(blob),prototype_bytes=min(base,len(raw)),ratio=len(raw)/len(stored),seconds=time.perf_counter()-t,exact=True)
            rows.append(row);print('NPM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
