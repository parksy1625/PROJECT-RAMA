import argparse,csv,math,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Neuron(nn.Module):
 def __init__(self,h,kind):
  super().__init__();self.kind=kind
  if kind in ['adaptive','polynomial','mixture','state','composite']: self.a=nn.Parameter(torch.zeros(h));self.b=nn.Parameter(torch.zeros(h))
 def forward(self,z):
  k=self.kind
  if k=='relu':return F.relu(z)
  if k=='gelu':return F.gelu(z)
  if k=='silu':return F.silu(z)
  if k=='tanh':return z.tanh()
  if k=='adaptive':return z*torch.sigmoid((1+self.a.tanh())*z+self.b)
  if k=='polynomial':return z+self.a.tanh()*z.square()/(1+z.square())+self.b.tanh()*z.tanh()
  if k=='mixture':return self.a.sigmoid()*F.gelu(z)+(1-self.a.sigmoid())*z.tanh()+self.b*z
  if k=='state':
   h=torch.zeros_like(z)
   for _ in range(3):h=torch.tanh(z+self.a.tanh()*h+self.b)
   return h
  return F.gelu(z)+self.a.tanh()*z*torch.sigmoid(z+self.b)
class Net(nn.Module):
 def __init__(self,n,k,budget):
  super().__init__()
  extra=2 if k in ['adaptive','polynomial','mixture','state','composite'] else 0
  h=max(1,(budget-n)//((3*n+2) if k=='multiplicative' else (2*n+1+extra)))
  self.k=k;self.inp=nn.Linear(n,h);self.out=nn.Linear(h,n)
  if k=='multiplicative':self.gate=nn.Linear(n,h)
  else:self.act=Neuron(h,k)
 def forward(self,x):
  z=self.inp(x)
  return self.out(z*F.silu(self.gate(x)) if self.k=='multiplicative' else self.act(z))
def main():
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
 n=a.n;torch.manual_seed(a.seed)
 w=torch.randn(n,n)/math.sqrt(n);v=torch.randn(n,n)/math.sqrt(n)
 x=torch.randn(5120,n);tr=x[:4096];va=x[4096:4608];te=x[4608:]
 tasks={'smooth':lambda x:torch.tanh(x@w)@v,'product':lambda x:(x@w)*(x@v),'periodic':lambda x:torch.sin(2*(x@w)),'conditional':lambda x:torch.where(x[:,:1]>0,x@w,x@v)}
 kinds=['relu','gelu','silu','tanh','adaptive','polynomial','multiplicative','mixture','state','composite']
 os.makedirs('results',exist_ok=True)
 with open(f'results/{n}-{a.seed}.csv','w') as f:
  out=csv.writer(f);out.writerow(['n','seed','task','kind','params','validation_error','test_error','train_seconds','inference_ms'])
  for task,fn in tasks.items():
   yt,yv,ye=fn(tr),fn(va),fn(te)
   for k in kinds:
    torch.manual_seed(a.seed+100);m=Net(n,k,2*n*n+2*n);opt=torch.optim.AdamW(m.parameters(),lr=.003);gen=torch.Generator().manual_seed(a.seed+200)
    best=float('inf');state=None;st=time.perf_counter()
    for step in range(1000):
     ix=torch.randint(len(tr),(64,),generator=gen);opt.zero_grad();loss=(m(tr[ix])-yt[ix]).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
     if (step+1)%100==0:
      with torch.no_grad():err=float((m(va)-yv).norm()/yv.norm())
      if err<best:best=err;state={key:v.detach().clone() for key,v in m.state_dict().items()}
    elapsed=time.perf_counter()-st
    if state is None:raise RuntimeError('No finite validation checkpoint')
    m.load_state_dict(state);m.eval()
    with torch.no_grad():
     err=float((m(te)-ye).norm()/ye.norm())
     for _ in range(10):m(te[:64])
     st=time.perf_counter()
     for _ in range(100):m(te[:64])
     ms=(time.perf_counter()-st)*10
    row=[n,a.seed,task,k,sum(p.numel() for p in m.parameters()),best,err,elapsed,ms];out.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
