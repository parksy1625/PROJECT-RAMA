import argparse, csv, os, time, math
import torch
from torch import nn
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'phase01'))
from benchmark import Matrix
torch.set_num_threads(2)
class Adaptive(nn.Module):
 def __init__(self,n,mode):
  super().__init__(); self.mode=mode
  self.parts=nn.ModuleList([Matrix(n,k,8) for k in ['diagonal','monarch','low_rank']])
  self.router=nn.Linear(n,3)
 def forward(self,x):
  g=self.router(x).softmax(-1)
  if self.mode=='sparse':
   idx=g.argmax(-1); y=torch.zeros_like(x)
   for i,m in enumerate(self.parts):
    mask=idx==i
    if mask.any(): y[mask]=m(x[mask])*g[mask,i,None]
   return y
  return sum(m(x)*g[:,i,None] for i,m in enumerate(self.parts))
class Net(nn.Module):
 def __init__(self,n,kind):
  super().__init__()
  if kind=='dense_matched':
   b=math.isqrt(n); b=b if n%b==0 else 8
   h=round((2*(n*(b+n//b+17)+3*n+3)-n)/(2*n+1))
   self.body=nn.Sequential(nn.Linear(n,h),nn.GELU(),nn.Linear(h,n))
  elif kind=='dense': self.body=nn.Sequential(nn.Linear(n,n),nn.GELU(),nn.Linear(n,n))
  elif kind=='hsm': self.body=nn.Sequential(Matrix(n,'hsm',8),nn.GELU(),Matrix(n,'hsm',8))
  elif kind=='monarch2': self.body=nn.Sequential(Matrix(n,'monarch',8),nn.GELU(),Matrix(n,'monarch',8))
  elif kind=='recurrent':
   self.cell=Matrix(n,'hsm',8); self.body=None
  else: self.body=nn.Sequential(Adaptive(n,kind),nn.GELU(),Adaptive(n,kind))
 def forward(self,x):
  if self.body is not None: return self.body(x)
  h=x
  for _ in range(2): h=h+torch.nn.functional.gelu(self.cell(h))
  return h
def main():
 p=argparse.ArgumentParser();p.add_argument('--n',type=int);p.add_argument('--seed',type=int);a=p.parse_args()
 n=a.n; torch.manual_seed(a.seed)
 w=torch.randn(n,n)/math.sqrt(n); v=torch.randn(n,n)/math.sqrt(n)
 x=torch.randn(4608,n); train=x[:4096]; test=x[4096:]
 targets={'linear':lambda x:x@w,'nonlinear':lambda x:torch.tanh(x@w)@v,'conditional':lambda x:torch.where(x[:,:1]>0,torch.sin(x@w),torch.tanh(x@v))}
 os.makedirs('results',exist_ok=True)
 with open(f'results/{n}-{a.seed}.csv','w') as f:
  out=csv.writer(f);out.writerow(['n','seed','task','model','parameters','test_relative_error','train_seconds','inference_ms'])
  for task,fn in targets.items():
   yt=fn(train); yv=fn(test)
   for kind in ['dense','dense_matched','hsm','monarch2','soft','sparse','recurrent']:
    torch.manual_seed(a.seed+100);m=Net(n,kind);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(a.seed+200);st=time.perf_counter()
    for step in range(1000):
     ix=torch.randint(len(train),(64,),generator=gen);opt.zero_grad();loss=(m(train[ix])-yt[ix]).square().mean();loss.backward();opt.step()
    elapsed=time.perf_counter()-st
    with torch.no_grad():
     err=float((m(test)-yv).norm()/yv.norm())
     for _ in range(5):m(test[:64])
     st=time.perf_counter()
     for _ in range(30):m(test[:64])
     ms=(time.perf_counter()-st)*1000/30
    row=[n,a.seed,task,kind,sum(p.numel() for p in m.parameters()),err,elapsed,ms];out.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
