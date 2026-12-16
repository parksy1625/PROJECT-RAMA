import argparse,json,time,resource
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
torch.set_num_threads(2)
V=int(a.task);D=64
def data(b,n,g):
    k=torch.randint(V,(b,n),generator=g);v=torch.randint(64,(b,n),generator=g)
    q=k.gather(1,torch.randint(n,(b,1),generator=g))
    ix=torch.where(k==q,torch.arange(n)[None,:],-1).max(1).values
    return k,v,q[:,0],v.gather(1,ix[:,None])[:,0]
class Model(nn.Module):
    def __init__(self,banks):
        super().__init__();self.banks=banks;self.d=D//banks
        self.key=nn.Embedding(V,self.d);self.val=nn.Embedding(64,D)
        self.rate=nn.Linear(self.d+D,1);self.out=nn.Linear(D,64)
    def forward(self,k,v,q,mode,chunk=16):
        B,N=k.shape;H=self.banks;d=self.d
        state=self.key.weight.new_zeros(B,H,d,D)
        batch=torch.arange(B)
        for start in range(0,N,chunk if mode=='parallel' else 1):
            ids=k[:,start:start+(chunk if mode=='parallel' else 1)]
            x=F.normalize(self.key(ids),dim=-1);y=self.val(v[:,start:start+ids.shape[1]])
            rate=self.rate(torch.cat([x,y],-1)).sigmoid()
            if mode=='sequential':
                b=ids[:,0]%H;u=x[:,0];s=state[batch,b]
                err=y[:,0]-torch.einsum('bi,bij->bj',u,s)
                state=state.index_put((batch,b),s+torch.einsum('bi,bj->bij',u,err*rate[:,0]))
            else:
                # Exact block delta rule: E + L E = rate*(Y-X S)
                h=F.one_hot(ids%H,H).to(x.dtype)
                z=(h.unsqueeze(-1)*x.unsqueeze(-2)).flatten(-2)
                flat=state.reshape(B,D,D)
                gram=z@z.transpose(1,2)
                L=torch.tril(gram*rate,diagonal=-1)
                rhs=rate*(y-z@flat)
                e=torch.linalg.solve_triangular(L+torch.eye(ids.shape[1]),rhs,upper=False,unitriangular=True)
                state=(flat+z.transpose(1,2)@e).reshape(B,H,d,D)
        qx=F.normalize(self.key(q),dim=-1)
        return self.out(torch.einsum('bi,bij->bj',qx,state[batch,q%H]))
rows=[]
for H in [8,16,32]:
    torch.manual_seed(a.seed);m=Model(H);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    g=torch.Generator().manual_seed(a.seed+100)
    k,v,q,y=data(4,37,g)
    with torch.no_grad():
        ref=m(k,v,q,'sequential')
        for C in [16,32,64]:torch.testing.assert_close(m(k,v,q,'parallel',C),ref,atol=2e-5,rtol=2e-4)
    for step in range(600):
        k,v,q,y=data(16,128,g);loss=F.cross_entropy(m(k,v,q,'parallel',32),y);opt.zero_grad();loss.backward();opt.step()
    for n in [128,512,4096,16384,65536]:
        g=torch.Generator().manual_seed(a.seed+200+n)
        samples=[data(4,n,g) for _ in range(8 if n<=4096 else 4)]
        for mode,C in [('sequential',1),('parallel',16),('parallel',32),('parallel',64)]:
            if mode=='sequential' and n>4096:continue
            hits=0;elapsed=0
            with torch.no_grad():
                for k,v,q,y in samples:
                    t=time.perf_counter();o=m(k,v,q,mode,C);elapsed+=time.perf_counter()-t;hits+=(o.argmax(1)==y).sum().item()
            row=dict(kind=f'bank{H}-{mode}{C}',task=a.task,seed=a.seed,length=n,accuracy=hits/(4*len(samples)),ms=elapsed*1000/len(samples),parameters=sum(p.numel() for p in m.parameters()),logical_state_bytes=16384,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rows.append(row);print('PBM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
