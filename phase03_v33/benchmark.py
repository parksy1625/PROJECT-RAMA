import argparse,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
torch.set_num_threads(2)
V=4096;D=64;H=8
g=torch.Generator().manual_seed(a.seed)
def data(n):
    k=torch.randint(V,(n,),generator=g)
    base=(k//64)%64
    v=torch.randint(64,(n,),generator=g) if a.task=='random' else torch.where(torch.rand(n,generator=g)<(.1 if a.task=='noisy' else 0),torch.randint(64,(n,),generator=g),base)
    return k,v
def delta(k,v,budget):
    d=budget//(4*H*D);s=torch.zeros(D*0+H*d,D)
    # deterministic random addresses, shared across chunks
    gen=torch.Generator().manual_seed(a.seed+77)
    addr=F.normalize(torch.randn(V,d,generator=gen),dim=-1)
    for i in range(0,len(k),64):
        ids=k[i:i+64];x=(F.one_hot(ids%H,H).float().unsqueeze(-1)*addr[ids].unsqueeze(-2)).flatten(-2)
        y=F.one_hot(v[i:i+64],64).float()
        L=torch.tril(x@x.T*.8,diagonal=-1)
        e=torch.linalg.solve_triangular(L+torch.eye(len(ids)),.8*(y-x@s),upper=False,unitriangular=True)
        s+=x.T@e
    return (addr[:,None,:]@s.reshape(H,d,D)[torch.arange(V)%H]).squeeze(1).argmax(1),s.numel()*4,addr.numel()*4
def table(k,v,budget,kind):
    # actual byte arrays; 255 denotes absent value
    if kind=='direct':
        t=torch.full((V,),255,dtype=torch.uint8)
        for i in range(len(k)):t[k[i]]=v[i].byte()
        return t.long(),t.numel(),0
    if kind=='hash':
        cap=min(V,budget//3);keys=torch.full((cap,),-1,dtype=torch.int16);vals=torch.full((cap,),255,dtype=torch.uint8)
        for i in range(len(k)):
            j=int(k[i])%cap;keys[j]=k[i].short();vals[j]=v[i].byte()
        q=torch.arange(V);j=q%cap
        return torch.where(keys[j].long()==q,vals[j].long(),255),cap*3,0
    # adaptive group mode, exact residual slots, and recent cache
    # counts are persistent and included in budget
    counts=torch.zeros(64,64,dtype=torch.int16)
    cap=min(V,(budget-counts.numel()*2-64)//3)
    keys=torch.full((cap,),-1,dtype=torch.int16);vals=torch.full((cap,),255,dtype=torch.uint8)
    modes=torch.zeros(64,dtype=torch.uint8)
    for i in range(len(k)):
        key=int(k[i]);val=int(v[i]);group=key//64
        if counts[group,val]>=30000:counts[group]//=2
        counts[group,val]+=1;modes[group]=counts[group].argmax().byte()
        j=key%cap;keys[j]=key;vals[j]=val
    q=torch.arange(V);j=q%cap
    pred=torch.where(keys[j].long()==q,vals[j].long(),modes[q//64].long())
    return pred,counts.numel()*2+64+cap*3,0
rows=[]
for n in [4096,16384,65536]:
    k,v=data(n);truth=torch.full((V,),255,dtype=torch.long)
    for i in range(n):truth[k[i]]=v[i]
    mask=truth!=255
    for budget in [16384,65536,262144]:
        for kind in ['delta','direct','hash','hierarchy']:
            t=time.perf_counter()
            pred,used,weights=delta(k,v,budget) if kind=='delta' else table(k,v,budget,kind)
            elapsed=time.perf_counter()-t
            assert used<=budget
            row=dict(kind=kind,task=a.task,seed=a.seed,length=n,budget=budget,accuracy=(pred[mask]==truth[mask]).float().mean().item(),ms=elapsed*1000,logical_state_bytes=used,address_bytes=weights,seen=int(mask.sum()))
            rows.append(row);print('HAM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
