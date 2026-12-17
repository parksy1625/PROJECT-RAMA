import argparse,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--width',type=int);p.add_argument('--task');a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
K=4096;V=256;H=a.width;budget=int(a.task.split('-')[1]);d=int((budget*1024/4/H)**.5)
class MBM(nn.Module):
    def __init__(self):
        super().__init__();self.key=nn.Embedding(K,d);self.val=nn.Embedding(V,d);self.route=nn.Embedding(K,H);self.head=nn.Linear(d,V);self.gate=nn.Embedding(K+V+256,1)
    def addresses(self,k):
        z=F.normalize(self.key(k),dim=-1)
        if a.task.startswith('fixed'):r=F.one_hot(k%H,H).float()
        else:
            p=self.route(k).softmax(-1);r=p+(F.one_hot(p.argmax(-1),H).float()-p).detach()
        return z,r
    def forward(self,k,v,q):
        z,r=self.addresses(k);qz,qr=self.addresses(q);vv=self.val(v)
        s=torch.zeros(k.shape[0],H,d,d)
        for i in range(k.shape[1]):
            u=z[:,i];rr=r[:,i];pred=torch.einsum('bd,bhde->bhe',u,s);s=s+torch.einsum('bh,bd,bhe->bhde',rr,u,vv[:,i,None,:]-pred)
        return self.head(torch.einsum('bh,bd,bhde->be',qr,qz,s))
    def evaluate(self,k,v,q,n,bits,latest,g):
        # Structured event stream; gate is evaluated on every token, including distractors.
        stream=torch.randint(K+V,K+V+256,(n,),generator=g)
        positions=torch.randperm(n-1,generator=g)[:len(k)*(2 if latest else 1)].sort().values
        keys=k.repeat(2) if latest else k
        values=torch.cat([torch.randint(V,(len(k),),generator=g),v]) if latest else v
        stream[positions]=keys
        direct=torch.zeros(K,dtype=torch.uint8);direct[keys]=values.to(torch.uint8)
        direct_ok=int(direct[q]==v[(k==q).nonzero()[0,0]])
        s=torch.zeros(H,d,d);fp=fn=0
        for i in range(0,n,4096):
            t=stream[i:i+4096];keep=self.gate(t).squeeze(-1)>0;truth=t<K
            fp+=int((keep&~truth).sum());fn+=int((~keep&truth).sum())
            # Ignore false positives only for value lookup; report them explicitly.
            ix=torch.where(keep&truth)[0]+i
            if not len(ix):continue
            ids=torch.searchsorted(positions,ix);kk=keys[ids];vv=self.val(values[ids]);z,r=self.addresses(kk)
            for j in range(len(ids)):
                h=int(r[j].argmax());u=z[j];s[h]+=torch.outer(u,vv[j]-u@s[h])
            if bits<32:
                levels=2**(bits-1)-1;scale=s.abs().amax((-2,-1),keepdim=True).clamp_min(1e-8)/levels;s=(s/scale).round().clamp(-levels,levels)*scale
        z,r=self.addresses(q);return self.head(z@s[int(r.argmax())]),fp,fn,direct_ok
m=MBM();opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(100+a.seed)
for step in range(1500):
    pairs=[8,16,32][min(step//500,2)]
    k=torch.rand(2,K,generator=g).argsort(-1)[:,:pairs];v=torch.randint(V,(2,pairs),generator=g);ix=torch.randint(pairs,(2,1),generator=g);q=k.gather(1,ix).squeeze(1);y=v.gather(1,ix).squeeze(1)
    tokens=torch.arange(K+V+256);loss=F.cross_entropy(m(k,v,q),y)+F.binary_cross_entropy_with_logits(m.gate(tokens).squeeze(-1),(tokens<K).float())
    if a.task.startswith('learned'):loss=loss+.1*(m.route.weight.softmax(-1).mean(0)-1/H).square().sum()
    opt.zero_grad();loss.backward();opt.step()
m.eval();rows=[]
with torch.no_grad():
    for pairs in [256,1024,4096]:
        for n in [16384,1048576]:
            for latest in [False,True]:
                for bits in [32,8]:
                    eg=torch.Generator().manual_seed(900+pairs+n+int(latest));correct=fp=fn=direct_correct=0;t=time.perf_counter()
                    for _ in range(32):
                        k=torch.randperm(K,generator=eg)[:pairs];v=torch.randint(V,(pairs,),generator=eg);ix=int(torch.randint(pairs,(1,),generator=eg));out,f,e,dc=m.evaluate(k,v,k[ix],n,bits,latest,eg);correct+=int(out.argmax()==v[ix]);fp+=f;fn+=e;direct_correct+=dc
                    row=dict(kind=a.task+'-'+str(H),seed=a.seed,pairs=pairs,length=n,latest=latest,precision=bits,correct=correct,total=32,fp=fp,fn=fn,seconds=time.perf_counter()-t,direct_correct=direct_correct,direct_bytes=K,state_bytes=H*d*d*4,params=sum(p.numel() for p in m.parameters()));rows.append(row);print('MBM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
