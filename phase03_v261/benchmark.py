import argparse,json,zlib
from pathlib import Path
import numpy as np
import torch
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
parents=torch.randint(2,(8,128),generator=g)
masks=torch.rand(8,8,128,generator=g)<.15
table=(parents[:,None,:]^masks.long()).reshape(64,128)
def data(n,seed):
    g=torch.Generator().manual_seed(seed)
    y=torch.randint(64,(n,),generator=g)
    x=table[y]
    noise={'clean':0,'noisy':.1,'random':.5}[a.task]
    return (x^(torch.rand(x.shape,generator=g)<noise).long()).float(),y
x,y=data(16384,a.seed+200)
t,u=data(65536,a.seed+300)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(128,128),nn.SiLU())
        self.coarse=nn.Linear(128,8)
        self.fine=nn.Linear(128,8 if a.kind!='flat' else 64)
        self.dec=nn.Sequential(nn.Linear(16 if a.kind!='flat' else 64,128),nn.SiLU(),nn.Linear(128,128))
    def forward(self,x):
        h=self.enc(x); c=self.coarse(h); f=self.fine(h)
        def hard(z):
            s=z.softmax(1); return s+(F.one_hot(z.argmax(1),z.shape[1]).float()-s).detach()
        z=hard(f) if a.kind=='flat' else torch.cat([hard(c),hard(f)],1)
        if a.kind=='coarse':z=torch.cat([hard(c),torch.zeros_like(hard(f))],1)
        return self.dec(z),c,f
m=Model()
opt=torch.optim.AdamW(m.parameters(),lr=.002)
if a.kind not in ['raw','zlib']:
    for step in range(1500):
        i=torch.randint(len(x),(128,))
        o,c,f=m(x[i]);loss=F.binary_cross_entropy_with_logits(o,x[i])
        if a.kind=='flat':loss+=F.cross_entropy(f,y[i])
        else:
            loss+=F.cross_entropy(c,y[i]//8)
            if a.kind!='coarse':loss+=F.cross_entropy(f,y[i]%8)
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        o,c,f=m(t); ci=c.argmax(1); fi=f.argmax(1)
        ids=fi if a.kind=='flat' else ci if a.kind=='coarse' else ci*8+fi
        bits=3 if a.kind=='coarse' else 6
        arr=ids.numpy().astype(np.uint8)
        payload=np.packbits(((arr[:,None]>>np.arange(bits-1,-1,-1))&1).astype(np.uint8)).tobytes()
        restored=(np.unpackbits(np.frombuffer(payload,dtype=np.uint8)).reshape(-1,bits)*(2**np.arange(bits-1,-1,-1))).sum(1)
        assert np.array_equal(restored,arr)
        k=torch.from_numpy(restored).long()
        if a.kind=='flat':z=F.one_hot(k,64).float(); parent=k//8; concept=k
        elif a.kind=='coarse':z=torch.cat([F.one_hot(k,8).float(),torch.zeros(len(k),8)],1);parent=k;concept=None
        else:z=torch.cat([F.one_hot(k//8,8),F.one_hot(k%8,8)],1).float();parent=k//8;concept=k
        pred=(m.dec(z)>0).float()
        base=(pred==t).float().mean().item()
        residual=b''
        if a.kind=='residual':
            residual=zlib.compress(np.packbits((pred!=t).numpy()).tobytes(),9)
            mask=np.unpackbits(np.frombuffer(zlib.decompress(residual),dtype=np.uint8)).reshape(t.shape)
            pred=(pred+torch.from_numpy(mask))%2
            assert torch.equal(pred,t)
        row=dict(parent_accuracy=(parent==u//8).float().mean().item(),concept_accuracy=None if concept is None else (concept==u).float().mean().item(),base_bit_accuracy=base,bit_accuracy=(pred==t).float().mean().item(),record_accuracy=(pred==t).all(1).float().mean().item(),code_bytes=len(payload),residual_bytes=len(residual),weight_bytes=sum(v.numel()*v.element_size() for v in m.state_dict().values()))
else:
    raw=np.packbits(t.numpy().astype(np.uint8)).tobytes()
    payload=raw if a.kind=='raw' else zlib.compress(raw,9)
    assert (payload if a.kind=='raw' else zlib.decompress(payload))==raw
    row=dict(bit_accuracy=1.,record_accuracy=1.,code_bytes=len(payload),residual_bytes=0,weight_bytes=0)
row.update(kind=a.kind,seed=a.seed,task=a.task,raw_bytes=len(t)*16)
row['total_ratio']=row['raw_bytes']/sum(row[k] for k in ['code_bytes','residual_bytes','weight_bytes'])
print('HCC',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(row))
