import argparse,csv,os,time,math
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Model(nn.Module):
 def __init__(self,m):
  super().__init__();self.m=m;self.e=nn.Embedding(258,64);self.q=nn.Linear(64,64);self.k=nn.Linear(64,64);self.v=nn.Linear(64,64);self.g=nn.Linear(192,1);self.p=nn.Parameter(torch.tensor(-2.2));self.pk=nn.Linear(64,64);self.pq=nn.Linear(64,64);self.o=nn.Linear(128,128);self.out=nn.Linear(128,128);self.expand=nn.Linear(64,128)
 def forward(self,x,order=False):
  B,T=x.shape;m=self.m;e=self.e(x);t=torch.arange(T,device=x.device)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,64,2,device=x.device)/64);p=torch.stack([t.sin(),t.cos()],-1).flatten(1)
  alpha=float(m[1:])/100 if m.startswith('p') else (self.p.sigmoid() if m=='a34' else (0.1 if m=='a29' else 0.))
  h=e+alpha*p;z=h[:,:-1];prev=F.pad(z[:,:-1],(0,0,1,0));prev2=F.pad(z[:,:-2],(0,0,2,0));k=self.k(prev);q=self.q(h[:,-1]);v=self.v(z)
  g=self.g(torch.cat([prev2,prev,z],-1)).sigmoid()
  if m in ['a35','a36','a40']:g=self.g(torch.cat([prev2,prev,z+p[:-1]],-1)).sigmoid()
  if m=='a38':k=self.expand(k);q=self.expand(q)
  k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1)
  if m=='attention':
   y=((q[:,None]*k).sum(-1)*16+g.squeeze(-1).clamp_min(1e-6).log()).softmax(-1).unsqueeze(-1)*v;y=y.sum(1)
  else:
   S=k.transpose(1,2)@(g*v);num=(q[:,None]@S).squeeze(1)
   den=(q*(g*k).sum(1)).sum(-1,keepdim=True).abs()+.01
   if m in ['a39','a40']:den=(g.squeeze(-1)*(k*q[:,None]).sum(-1).square()).sum(1,keepdim=True).sqrt()+.1
   y=num/den
  r=torch.zeros_like(y)
  if m in ['a35','a36','a40']:
   pk=F.normalize(self.pk(p[:-1]),dim=-1);pq=F.normalize(self.pq(p[-1]),dim=-1);r=(pq[None,None]@(pk.T@(g*v))).squeeze(1)
  return self.out(F.silu(self.o(torch.cat([y,r],-1))))
def batch(T,n,g,order=False,B=8):
 x=torch.randint(0,256,(B,T),generator=g);keys=torch.rand(B,128,generator=g).argsort(1)[:,:n];vals=torch.rand(B,128,generator=g).argsort(1)[:,:n];slots=torch.rand(B,(T-1)//3,generator=g).argsort(1)[:,:n]*3
 if order:
  keys[:,1]=keys[:,0];idx=torch.where(slots[:,0]>slots[:,1],0,1).unsqueeze(1)
 else:idx=torch.randint(n,(B,1),generator=g)
 x.scatter_(1,slots,256);x.scatter_(1,slots+1,keys);x.scatter_(1,slots+2,vals+128);x[:,-1]=keys.gather(1,idx).squeeze(1)
 return x,vals.gather(1,idx).squeeze(1)
def evaluate(m,T,n,seed,order):
 g=torch.Generator().manual_seed(seed);a=0
 with torch.no_grad():
  for _ in range(32):
   x,y=batch(T,n,g,order);a+=float((m(x,order).argmax(-1)==y).float().mean())
 return a/32
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--steps',type=int,default=5000);a=p.parse_args();os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','length','pairs','accuracy','validation','forward_ms','params'])
  for order in [False,True]:
   torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100);best=-1
   for step in range(1,a.steps+1):
    x,y=batch(128,16,g,order);opt.zero_grad();loss=F.cross_entropy(m(x,order),y);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if step%250==0:
     ac=evaluate(m,128,16,a.seed+200,order)
     if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
   m.load_state_dict(state);m.eval()
   for T,n in [(128,16),(256,16),(256,32),(1024,16),(1024,32),(4096,16),(4096,128)]:
    ac=evaluate(m,T,n,a.seed+300,order);x,_=batch(T,n,g,order)
    with torch.no_grad():
     for _ in range(3):m(x,order)
     st=time.perf_counter()
     for _ in range(10):m(x,order)
     ms=(time.perf_counter()-st)*100
    row=[a.kind,a.seed,'latest' if order else 'retrieval',T,n,ac,best,ms,sum(p.numel() for p in m.parameters())];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
