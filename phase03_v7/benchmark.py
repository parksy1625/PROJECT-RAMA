import argparse,csv,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Model(nn.Module):
 def __init__(self,m):
  super().__init__();self.m=m;self.e=nn.Embedding(258,64);self.k=nn.Linear(64,64);self.q=nn.Linear(64,64);self.v=nn.Linear(64,64);self.g=nn.Linear(192,1);self.addr=nn.Linear(64,128);self.bank=nn.Linear(64,4);self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,128))
 def forward(self,x):
  B,T=x.shape;h=self.e(x);z=h[:,2:-1:3];prev=h[:,1:-1:3];marker=h[:,:-3:3];g=self.g(torch.cat([marker,prev,z],-1)).sigmoid();k=F.normalize(self.k(prev),dim=-1);q=F.normalize(self.q(h[:,-1]),dim=-1);v=self.v(z);m=self.m
  if m=='attention':
   y=(((k*q[:,None]).sum(-1)*16+g.squeeze(-1).clamp_min(1e-6).log()).softmax(-1).unsqueeze(-1)*v).sum(1)
  elif m=='a39':
   S=k.transpose(1,2)@(g*v);y=(q[:,None]@S).squeeze(1)/((g.squeeze(-1)*(k*q[:,None]).sum(-1).square()).sum(1,keepdim=True).sqrt()+.1)
  elif m=='oracle':
   a=(x[:,1:-1:3]==x[:,-1:])&(x[:,:-3:3]==256);idx=(a*torch.arange(1,a.size(1)+1)).argmax(1);y=v[torch.arange(B),idx]
  else:
   if m in ['a43','a45','a47','a48']:
    k=self.addr(prev).softmax(-1);q=self.addr(h[:,-1]).softmax(-1)
    if m in ['a45','a48']:
     k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1)
   H=4 if m=='a46' else 1
   if H==4:
    k=k.reshape(B,-1,H,16);q=q.reshape(B,H,16);v=v.reshape(B,-1,H,16)
   else:k=k.unsqueeze(2);q=q.unsqueeze(1);v=v.unsqueeze(2)
   S=k.new_zeros(B,H,k.size(-1),v.size(-1))
   for i in range(k.size(1)):
    ki=k[:,i];vi=v[:,i];gi=g[:,i,None];old=(ki.unsqueeze(-2)@S).squeeze(-2)
    if m=='a42':delta=vi-old
    elif m=='a44':delta=vi-old*torch.sigmoid(4*old.norm(dim=-1,keepdim=True)-1)
    elif m=='a43':delta=vi-old
    elif m=='a47':delta=vi-old;S=S*(1-.01*gi.unsqueeze(-1))
    else:delta=vi-old
    rate=gi if m!='a41' else .5*gi
    S=S+rate.unsqueeze(-1)*ki.unsqueeze(-1)*delta.unsqueeze(-2)
   y=(q.unsqueeze(-2)@S).squeeze(-2).reshape(B,64)
  return self.out(y)
def batch(T,n,g,task,B=8):
 # T=3*blocks+1; random marked records among unmarked distractors.
 x=torch.randint(0,256,(B,T),generator=g);keys=torch.rand(B,128,generator=g).argsort(1)[:,:n];vals=torch.randint(128,(B,n),generator=g);slots=torch.rand(B,(T-1)//3,generator=g).argsort(1)[:,:n]*3
 if task=='latest':
  keys[:,1]=keys[:,0];idx=torch.where(slots[:,0]>slots[:,1],0,1).unsqueeze(1)
 else:idx=torch.randint(n,(B,1),generator=g)
 x.scatter_(1,slots,256);x.scatter_(1,slots+1,keys);x.scatter_(1,slots+2,vals+128);x[:,-1]=keys.gather(1,idx).squeeze(1)
 return x,vals.gather(1,idx).squeeze(1)
def evaluate(m,T,n,seed,task):
 g=torch.Generator().manual_seed(seed);a=0
 with torch.no_grad():
  for _ in range(16):
   x,y=batch(T,n,g,task);a+=float((m(x).argmax(-1)==y).float().mean())
 return a/16
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--steps',type=int,default=3000);a=p.parse_args();torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100);best=-1
 for step in range(1,a.steps+1):
  x,y=batch(127,16,g,a.task);opt.zero_grad();loss=F.cross_entropy(m(x),y);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if step%250==0:
   ac=evaluate(m,127,16,a.seed+200,a.task)
   if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(state);m.eval();os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}-{a.task}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','length','pairs','accuracy','validation','forward_ms','params'])
  for T,n in [(127,16),(256,32),(1024,16),(1024,32),(4096,16),(4096,128)]:
   ac=evaluate(m,T,n,a.seed+300,a.task);x,_=batch(T,n,g,a.task)
   with torch.no_grad():
    m(x);st=time.perf_counter()
    for _ in range(3):m(x)
    ms=(time.perf_counter()-st)*1000/3
   row=[a.kind,a.seed,a.task,T,n,ac,best,ms,sum(p.numel() for p in m.parameters())];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
