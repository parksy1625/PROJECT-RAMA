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
    return nn.Sequential(nn.Linear(8,h),N8(),nn.Linear(h,d))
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
    n,d,h=struct.unpack('<III',blob[1:13]);off=13
    def read():
        nonlocal off
        s=struct.unpack('<I',blob[off:off+4])[0];off+=4;v=blob[off:off+s];off+=s
        return zlib.decompress(v[1:]) if v[:1]==b'Z' else v[1:]
    weights,ids,res=read(),read(),read();m=model(h,d);o=0
    with torch.no_grad():
        for p in m.parameters():
            s=p.numel();p.copy_(torch.from_numpy(np.frombuffer(weights,dtype='<f4',count=s,offset=o).copy()).reshape(p.shape));o+=4*s
    out=predict(m,np.frombuffer(ids,dtype=np.uint8));size=(n*d+7)//8
    mask=np.unpackbits(np.frombuffer(res[:size],dtype=np.uint8))[:n*d].astype(bool).reshape(n,d)
    out[mask]=np.frombuffer(res[size:],dtype=np.uint8);return out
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
    for h in [8,16,32,64]:
        t=time.perf_counter();m=model(h,d);opt=torch.optim.Adam(m.parameters(),lr=.01)
        f=features(ids);y=torch.from_numpy(x.astype(np.float32)/255)
        for step in range(1500):
            ix=rng.choice(train,128,replace=True);loss=(m(f[ix])-y[ix]).abs().mean();opt.zero_grad();loss.backward();opt.step()
        pred=predict(m,ids);mask=x!=pred
        weights=b''.join(p.detach().numpy().astype('<f4').tobytes() for p in m.parameters())
        residual=np.packbits(mask.ravel()).tobytes()+x[mask].tobytes()
        blob=b'N'+struct.pack('<III',n,d,h)+section(weights)+section(ids.tobytes())+section(residual)
        raw=b'R'+struct.pack('<II',n,d)+x.tobytes()
        assert np.array_equal(decode(blob),x)
        stored=min([blob,raw],key=len);assert np.array_equal(decode(stored),x)
        # Direct prototype baseline, learned only from training IDs; unseen IDs predict zero.
        tab=np.zeros((256,d),dtype=np.uint8)
        for key in np.unique(ids[train]):
            v=x[train[ids[train]==key]];tab[key]=np.array([np.bincount(v[:,j],minlength=256).argmax() for j in range(d)],dtype=np.uint8)
        pm=x!=tab[ids];base=13+len(section(tab.tobytes()))+len(section(ids.tobytes()))+len(section(np.packbits(pm.ravel()).tobytes()+x[pm].tobytes()))
        row=dict(seed=a.seed,task=a.task,width=d,n=n,k=h,raw_bytes=len(raw),hmc_bytes=len(stored),zlib_bytes=len(zlib.compress(x.tobytes(),9))+9,prediction_accuracy=float((~mask).mean()),heldout_accuracy=float((~mask[test]).mean()),heldout_mae=float(np.abs(pred[test].astype(float)-x[test]).mean()),model_bytes=len(weights),neural_bytes=len(blob),prototype_bytes=min(base,len(raw)),ratio=len(raw)/len(stored),seconds=time.perf_counter()-t,exact=True)
        rows.append(row);print('NPM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
