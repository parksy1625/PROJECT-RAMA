import argparse,csv,os,time,math
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Model(nn.Module):
 def __init__(self,kind,d=64):
  super().__init__();self.kind=kind;self.e=nn.Embedding(258,d);self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.g=nn.Linear(2*d,1);self.oldg=nn.Linear(d,1);self.o=nn.Linear(d,d);self.out=nn.Linear(d,128);self.a=nn.Parameter(torch.zeros(d));self.b=nn.Parameter(torch.zeros(d))
 def forward(self,x):
  B,T=x.shape;m=self.kind;h=self.e(x);pos=torch.arange(T,device=x.device)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,64,2,device=x.device)/64);p=torch.stack([pos.sin(),pos.cos()],-1).flatten(1)
  if m not in ['a29','a32']:h=h+p
  else:h=h+.1*p
  z=h[:,:-1];prev=F.pad(z[:,:-1],(0,0,1,0));q=self.q(h[:,-1]);k=self.k(prev);v=self.v(z)
  if m=='attention':
   score=(q[:,None]*k).sum(-1)/8;y=(score.softmax(-1).unsqueeze(-1)*v).sum(1);return self.out(F.silu(self.o(y))),k.new_zeros(())
  g=self.oldg(z).sigmoid() if m in ['a19','a26','a27','a29','a30','a31'] else self.g(torch.cat([prev,z],-1)).sigmoid()
  H=4 if m in ['a27','a32'] else 1;D=64//H
  k=F.normalize(k.reshape(B,T-1,H,D),dim=-1);q=F.normalize(q.reshape(B,H,D),dim=-1);v=v.reshape(B,T-1,H,D)
  K=k.transpose(1,2);V=v.transpose(1,2);G=g[:,None]
  if m=='a28':
   S=x.new_zeros(B,H,D,D,dtype=h.dtype)
   for st in range(0,T-1,32):
    kk=K[:,:,st:st+32];vv=V[:,:,st:st+32];gg=G[:,:,st:st+32];S=S*.99+kk.transpose(-1,-2)@(gg*(vv-kk@S))
  else:S=K.transpose(-1,-2)@(G*V)
  den=(q*(G*K).sum(-2)).sum(-1,keepdim=True).abs()+1e-3;y=(q.unsqueeze(-2)@S).squeeze(-2)/den
  y=self.o(y.reshape(B,64));y=F.silu(y)+self.a.tanh()*y.sin()+self.b.tanh()*y.square()/(1+y.square()) if m in ['a31','a32'] else F.silu(y)
  reg=k.new_zeros(())
  if m in ['a26','a32']:
   E=F.normalize(self.k(self.e.weight[:128]),dim=-1);gram=E.T@E;reg=(gram-torch.eye(64,device=x.device)*2).square().mean()
  return self.out(y),reg
def batch(T,n,g,B=8):
 # Pairs are contiguous but randomly positioned among noise; marker separates real pairs from distractors.
 x=torch.randint(0,256,(B,T),generator=g);keys=torch.rand(B,128,generator=g).argsort(1)[:,:n];vals=torch.rand(B,128,generator=g).argsort(1)[:,:n];idx=torch.randint(n,(B,1),generator=g)
 # Random nonoverlapping three-token blocks.
 slots=torch.rand(B,(T-1)//3,generator=g).argsort(1)[:,:n]*3
 x.scatter_(1,slots,256);x.scatter_(1,slots+1,keys);x.scatter_(1,slots+2,vals+128);x[:,-1]=keys.gather(1,idx).squeeze(1)
 return x,vals.gather(1,idx).squeeze(1)
def evaluate(m,T,n,seed):
 g=torch.Generator().manual_seed(seed);acc=ls=0
 with torch.no_grad():
  for _ in range(32):
   x,y=batch(T,n,g);z,_=m(x);acc+=float((z.argmax(-1)==y).float().mean());ls+=float(F.cross_entropy(z,y))
 return acc/32,ls/32
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--steps',type=int,default=3000);a=p.parse_args();torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100);best=-1;state=None;st=time.perf_counter()
 for step in range(1,a.steps+1):
  T,n=(32,4) if a.kind in ['a30','a32'] and step<=a.steps//3 else ((64,8) if a.kind in ['a30','a32'] and step<=2*a.steps//3 else (128,16))
  x,y=batch(T,n,g);opt.zero_grad();z,r=m(x);loss=F.cross_entropy(z,y)+.1*r;loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if step%250==0:
   ac,_=evaluate(m,128,16,a.seed+200)
   if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(state);m.eval();sec=time.perf_counter()-st;os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','length','pairs','validation_accuracy','test_accuracy','test_loss','train_seconds','forward_ms','params'])
  for T,n in [(32,4),(64,8),(128,16),(256,32),(1024,32),(4096,128)]:
   ac,ls=evaluate(m,T,n,a.seed+300);x,_=batch(T,n,g)
   with torch.no_grad():
    for _ in range(3):m(x)
    t=time.perf_counter()
    for _ in range(10):m(x)
    ms=(time.perf_counter()-t)*100
   row=[a.kind,a.seed,T,n,best,ac,ls,sec,ms,sum(p.numel() for p in m.parameters())];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
