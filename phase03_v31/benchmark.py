import argparse,json,time,resource
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
torch.set_num_threads(2)
D=64;V=64
def data(b,n,g):
    keys=torch.randint(V,(b,n),generator=g);vals=torch.randint(V,(b,n),generator=g)
    q=torch.randint(V,(b,1),generator=g)
    if a.task=='unique':
        keys=torch.rand(b,V,generator=g).argsort(1)[:,:n];q=keys.gather(1,torch.randint(n,(b,1),generator=g))
    else:q=keys.gather(1,torch.randint(n,(b,1),generator=g))
    idx=torch.where(keys==q,torch.arange(n)[None,:],-1).max(1).values
    return keys,vals,q[:,0],vals.gather(1,idx[:,None])[:,0]
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.key=nn.Embedding(V,D);self.val=nn.Embedding(V,D)
        self.k=nn.Linear(D,D);self.v=nn.Linear(D,D);self.q=nn.Linear(D,D)
        self.g=nn.Linear(2*D,D);self.o=nn.Linear(D,V)
    def forward(self,keys,vals,q):
        query_ids=q
        k=self.k(self.key(keys));v=self.v(self.val(vals));q=self.q(self.key(q))
        g=self.g(torch.cat([k,v],-1)).sigmoid()
        if self.kind in ['attention','position_attention'] :
            scores=torch.einsum('bd,bnd->bn',q,k)/D**.5
            if self.kind=='position_attention':scores=scores+torch.arange(k.shape[1],device=k.device)*.05
            out=scores.softmax(1)[:,None,:]@v
            return self.o(out[:,0])
        k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1)
        if self.kind.startswith('bank'):
            banks=int(self.kind[4:]);d=D//banks
            kk=F.normalize(k[:,:,:d],dim=-1);qq=F.normalize(q[:,:d],dim=-1)
            state=k.new_zeros(k.shape[0],banks,d,D);batch=torch.arange(k.shape[0])
            for i in range(k.shape[1]):
                b=keys[:,i]%banks;old=state[batch,b];ki=kk[:,i];vi=v[:,i];rate=g[:,i].mean(1,keepdim=True)
                err=vi-torch.einsum('bi,bij->bj',ki,old)
                new=old+torch.einsum('bi,bj->bij',ki,err*rate)
                state=state.index_put((batch,b),new)
            return self.o(torch.einsum('bi,bij->bj',qq,state[batch,query_ids%banks]))
        s=k.new_zeros(k.shape[0],D,D);z=k.new_zeros(k.shape[0],D)
        for i in range(k.shape[1]):
            ki=k[:,i];vi=v[:,i];gi=g[:,i]
            if self.kind=='ssm_proxy':
                z=gi*z+(1-gi)*ki*vi
            elif self.kind=='rwkv_proxy':
                s=s*.98+torch.einsum('bi,bj->bij',ki,vi)
            else:
                old=torch.einsum('bi,bij->bj',ki,s)
                rate=gi.mean(1,keepdim=True)
                if self.kind=='rama_proxy':
                    hard=(rate>.5).float();rate=rate+(hard-rate).detach()
                s=s+torch.einsum('bi,bj->bij',ki,(vi-old)*rate)
        out=z*q if self.kind=='ssm_proxy' else torch.einsum('bi,bij->bj',q,s)
        return self.o(out)
rows=[]
for kind in ['attention','position_attention','delta_proxy','rama_proxy','bank2','bank4','bank8']:
    torch.manual_seed(a.seed);m=Model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    g=torch.Generator().manual_seed(a.seed+100)
    for step in range(600):
        k,v,q,y=data(16,32,g);loss=F.cross_entropy(m(k,v,q),y);opt.zero_grad();loss.backward();opt.step()
    for n in ([16,32,64] if a.task=='unique' else [32,128,512,1024,4096,16384]):
        g=torch.Generator().manual_seed(a.seed+200+n);hits=0;elapsed=0
        with torch.no_grad():
            for _ in range(8 if n<=512 else 2):
                k,v,q,y=data(16,n,g);t=time.perf_counter();o=m(k,v,q);elapsed+=time.perf_counter()-t;hits+=(o.argmax(1)==y).sum().item()
        row=dict(kind=kind,task=a.task,seed=a.seed,length=n,accuracy=hits/(128 if n<=512 else 32),ms=elapsed*1000/(8 if n<=512 else 2),process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,parameters=sum(p.numel() for p in m.parameters()),logical_state_bytes=4*(2*n*D if kind in ['attention','position_attention'] else D if kind=='ssm_proxy' else D*D))
        rows.append(row);print('COMPARE',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
