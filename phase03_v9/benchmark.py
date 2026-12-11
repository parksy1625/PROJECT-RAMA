import argparse,csv,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Model(nn.Module):
 def __init__(self,m):
  super().__init__();self.m=m;self.e=nn.Embedding(1026,64);self.k=nn.Linear(64,64);self.q=nn.Linear(64,64);self.v=nn.Linear(64,64);self.g=nn.Linear(192,1);self.addr=nn.Linear(64,128);self.bank=nn.Linear(64,4);self.address=nn.Linear(64,{'a57':128,'a58':256,'a59':512,'a60':256,'a61':256,'a62':128,'a63':256,'a64':256}.get(m,64));self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,512))
 def forward(self,x):
  B,T=x.shape;h=self.e(x);z=h[:,2:-1:3];prev=h[:,1:-1:3];marker=h[:,:-3:3];g=self.g(torch.cat([marker,prev,z],-1)).sigmoid();k=F.normalize(self.k(prev),dim=-1);q=F.normalize(self.q(h[:,-1]),dim=-1);v=self.v(z);m=self.m
  if m in ['attention','attention_recency']:
   score=(k*q[:,None]).sum(-1)*16+g.squeeze(-1).clamp_min(1e-6).log()
   if m=='attention_recency':score=score+torch.arange(k.size(1),device=x.device)*.1
   y=(score.softmax(-1).unsqueeze(-1)*v).sum(1)
  else:
   if m in ['a57','a58','a59','a60','a61','a62','a63','a64']:
    k=self.address(prev);q=self.address(h[:,-1])
    if m in ['a60','a64']:
     def sparse(z):
      idx=z.abs().topk(16,dim=-1).indices;return torch.zeros_like(z).scatter(-1,idx,z.gather(-1,idx))
     k=sparse(k);q=sparse(q)
    k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1)
    if m=='a63':g=g/(1+k.abs().sum(-1,keepdim=True)/16)
   rate=.5*g
   if m in ['a51','a56','a64']:rate=g*(.25+.75*g)
   def delta(k,v,rate,chunk):
    S=k.new_zeros(B,k.size(-1),v.size(-1))
    for st in range(0,k.size(1),chunk):
     K=k[:,st:st+chunk];V=v[:,st:st+chunk];R=rate[:,st:st+chunk]
     if chunk==1:
      S=S+K.transpose(1,2)@(R*(V-K@S))
     else:
      L=torch.tril((K@K.transpose(1,2))*R,diagonal=-1)
      E=torch.linalg.solve_triangular(L+torch.eye(K.size(1),device=x.device),R*(V-K@S),upper=False,unitriangular=True)
      S=S+K.transpose(1,2)@E
    return S
   chunk=1 if m=='a41' else (32 if m=='a49' else 64)
   if m in ['a54','a56','a62','a64']:
    weights=self.bank(prev).softmax(-1);qw=self.bank(h[:,-1]).softmax(-1)
    y=sum((q[:,None]@delta(k,v,rate*weights[:,:,i:i+1],chunk)).squeeze(1)*qw[:,i:i+1] for i in range(4))
   elif m=='a55':
    y=.5*(q[:,None]@delta(k,v,rate,chunk)).squeeze(1)+.5*(q[:,None]@delta(k[:,-32:],v[:,-32:],rate[:,-32:],chunk)).squeeze(1)
   else:y=(q[:,None]@delta(k,v,rate,chunk)).squeeze(1)
   if m in ['a52','a56','a64']:y=y/((rate.squeeze(-1)*(k*q[:,None]).sum(-1).square()).sum(1,keepdim=True).sqrt()+.1)
  return self.out(y)
def batch(T,n,g,task,B=8):
 # T=3*blocks+1; random marked records among unmarked distractors.
 x=torch.randint(0,1024,(B,T),generator=g);keys=torch.rand(B,512,generator=g).argsort(1)[:,:n];vals=torch.randint(512,(B,n),generator=g);slots=torch.rand(B,(T-1)//3,generator=g).argsort(1)[:,:n]*3
 if task=='latest':
  keys[:,1]=keys[:,0];idx=torch.where(slots[:,0]>slots[:,1],0,1).unsqueeze(1)
 else:idx=torch.randint(n,(B,1),generator=g)
 x.scatter_(1,slots,1024);x.scatter_(1,slots+1,keys);x.scatter_(1,slots+2,vals+512);x[:,-1]=keys.gather(1,idx).squeeze(1)
 return x,vals.gather(1,idx).squeeze(1)
def evaluate(m,T,n,seed,task):
 g=torch.Generator().manual_seed(seed);a=0
 with torch.no_grad():
  for _ in range(16):
   x,y=batch(T,n,g,task);a+=float((m(x).argmax(-1)==y).float().mean())
 return a/16
def check_equivalence():
 torch.manual_seed(123);a=Model('a41');b=Model('a49');b.load_state_dict(a.state_dict());x,_=batch(127,16,torch.Generator().manual_seed(4),'latest');u=a(x);v=b(x);torch.testing.assert_close(u,v,atol=1e-5,rtol=1e-4);u.sum().backward();v.sum().backward()
 for (n,p),(n2,q) in zip(a.named_parameters(),b.named_parameters()):
  if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-4)
def main():
 check_equivalence()
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--steps',type=int,default=3000);a=p.parse_args();torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100);best=-1
 for step in range(1,a.steps+1):
  x,y=batch(385,64,g,a.task);opt.zero_grad();loss=F.cross_entropy(m(x),y)
  if a.kind=='a61':
   E=F.normalize(m.address(m.e.weight[:512]),dim=-1);G=E.T@E;loss=loss+.1*(G-torch.eye(G.size(0))*512/G.size(0)).square().mean()
  loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if step%250==0:
   ac=evaluate(m,385,64,a.seed+200,a.task)
   if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(state);m.eval();os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}-{a.task}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','length','pairs','accuracy','validation','forward_ms','params'])
  for T,n in [(4096,16),(4096,32),(4096,64),(4096,128),(4096,256),(4096,512),(385,64)]:
   ac=evaluate(m,T,n,a.seed+300,a.task);x,_=batch(T,n,g,a.task)
   with torch.no_grad():
    m(x);st=time.perf_counter()
    for _ in range(3):m(x)
    ms=(time.perf_counter()-st)*1000/3
   row=[a.kind,a.seed,a.task,T,n,ac,best,ms,sum(p.numel() for p in m.parameters())];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
