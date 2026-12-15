import argparse, json, zlib, time
from pathlib import Path
import torch
import numpy as np
import struct
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser()
p.add_argument('--kind',required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--task',required=True)
a=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(a.seed)
g=torch.Generator().manual_seed(a.seed+100)
table=torch.randint(0,2,(64,128),generator=g).float()
def data(n,g):
    y=torch.randint(64,(n,),generator=g)
    x=table[y].clone()
    noise={'clean':0.,'noisy':.1,'random':.5}[a.task]
    x=(x+(torch.rand(x.shape,generator=g)<noise).float())%2
    return x,y
train,labels=data(16384,g)
test,target=data(65536,torch.Generator().manual_seed(a.seed+999))
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,16))
        self.dec=nn.Sequential(nn.Linear(16,128),nn.SiLU(),nn.Linear(128,128))
        self.head=nn.Linear(16,64)
        self.book=nn.Parameter(torch.randn(64,16)*.2)
    def forward(self,x):
        z=self.enc(x); aux=z.new_zeros(())
        if a.kind in ['vq','vqtask','residual']:
            ids=torch.cdist(z,self.book).argmin(1); q=self.book[ids]
            aux=(q-z.detach()).square().mean()+.25*(z-q.detach()).square().mean()
            probs=(-torch.cdist(z,self.book)/.5).softmax(1).mean(0)
            aux=aux+.1*(probs*(probs+1e-8).log()).sum()
            h=z+(q-z).detach()
        else:
            s=z.sigmoid(); ids=(s>.5).long(); h=s+(ids.float()-s).detach()
            if a.kind=='sparse':aux=.001*s.mean()+.01*(s.mean(0)-.25).square().mean()
        return self.dec(h),self.head(h),ids,aux
m=Model()
opt=torch.optim.AdamW(m.parameters(),lr=.002)
start=time.perf_counter()
if a.kind not in ['raw','zlib']:
    for step in range(1500):
        ix=torch.randint(len(train),(128,),generator=g)
        out,logits,ids,aux=m(train[ix])
        loss=F.binary_cross_entropy_with_logits(out,train[ix])+aux
        if a.kind in ['task','vqtask','residual']:loss=loss+F.cross_entropy(logits,labels[ix])
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        out,logits,ids,_=m(test)
        pred=(out>0).float()
        bits=6 if ids.ndim==1 else 16
        arr=ids.numpy().astype(np.uint8)
        if bits==6: arr=((arr[:,None] >> np.arange(5,-1,-1)) & 1).astype(np.uint8)
        payload=np.packbits(arr).tobytes()
        restored=np.unpackbits(np.frombuffer(payload,dtype=np.uint8))[:len(test)*bits].reshape(len(test),bits)
        if bits==6: restored=(restored*(2**np.arange(5,-1,-1))).sum(1)
        assert np.array_equal(restored,ids.numpy())
        h=m.book[torch.from_numpy(restored).long()] if bits==6 else torch.from_numpy(restored).float()
        with torch.no_grad(): pred=(m.dec(h)>0).float(); logits=m.head(h)
        code_bytes=len(payload)
        weights=sum(v.numel()*v.element_size() for v in m.state_dict().values())
        residual_bytes=0
        if a.kind=='residual':
            import numpy as np
            residual=zlib.compress(np.packbits((pred!=test).numpy()).tobytes(),9)
            residual_bytes=len(residual)
            mask=np.unpackbits(np.frombuffer(zlib.decompress(residual),dtype=np.uint8)).reshape(test.shape)
            pred=(pred+torch.from_numpy(mask))%2
            assert torch.equal(pred,test)
        row=dict(bit_accuracy=(pred==test).float().mean().item(),record_accuracy=(pred==test).all(1).float().mean().item(),concept_accuracy=(logits.argmax(1)==target).float().mean().item() if a.kind in ['task','vqtask','residual'] else None,code_bytes=code_bytes,weight_bytes=weights,residual_bytes=residual_bytes,code_utilization=int(ids.unique().numel()) if ids.ndim==1 else None)
else:
    import numpy as np
    raw=np.packbits(test.numpy().astype(np.uint8)).tobytes()
    row=dict(bit_accuracy=1.,record_accuracy=1.,concept_accuracy=None,code_bytes=len(raw if a.kind=='raw' else zlib.compress(raw,9)),weight_bytes=0,residual_bytes=0)
row.update(kind=a.kind,seed=a.seed,task=a.task,raw_bytes=len(test)*16,seconds=time.perf_counter()-start)
row['payload_ratio']=row['raw_bytes']/(row['code_bytes']+row['residual_bytes'])
row['total_ratio']=row['raw_bytes']/(row['code_bytes']+row['residual_bytes']+row['weight_bytes'])
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(row))
print('NCC',json.dumps(row),flush=True)
