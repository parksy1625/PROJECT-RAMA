import torch, math, time, csv, os
from torch import nn
torch.set_num_threads(2)
class Matrix(nn.Module):
 def __init__(self,n,kind,r):
  super().__init__()
  self.n,self.kind,self.r=n,kind,r
  b=math.isqrt(n)
  self.b=b if n%b==0 else 8
  def p(*s): return nn.Parameter(torch.randn(*s)*0.1)
  if kind=='dense': self.w=p(n,n)
  if kind in ('diagonal','hsm'): self.d=p(n)
  if kind in ('low_rank','hsm'): self.u=p(n,r); self.v=p(r,n)
  if kind in ('monarch','hsm'): self.a=p(n//self.b,self.b,self.b); self.c=p(self.b,n//self.b,n//self.b)
  if kind=='kronecker': self.a=p(n//self.b,n//self.b); self.c=p(self.b,self.b)
  if kind=='butterfly': self.f=nn.Parameter(torch.randn(int(math.log2(n)),n//2,2,2)*0.1+torch.eye(2))
 def forward(self,x):
  n,b=self.n,self.b
  if self.kind=='dense': return x@self.w
  if self.kind=='diagonal': return x*self.d
  if self.kind=='low_rank': return (x@self.u)@self.v
  if self.kind=='kronecker': return (self.a.T@x.reshape(-1,n//b,b)@self.c).reshape(-1,n)
  if self.kind=='butterfly':
   for s,f in enumerate(self.f):
    z=x.reshape(-1,n//(2**(s+1)),2,2**s).transpose(-1,-2).reshape(-1,n//2,2)
    x=torch.einsum('bpi,pij->bpj',z,f).reshape(-1,n//(2**(s+1)),2**s,2).transpose(-1,-2).reshape(-1,n)
   return x
  y=torch.einsum('bgi,gij->bgj',x.reshape(-1,n//b,b),self.a).transpose(1,2)
  y=torch.einsum('bgi,gij->bgj',y,self.c).transpose(1,2).reshape(-1,n)
  return y if self.kind=='monarch' else y+x*self.d+(x@self.u)@self.v
def main():
 os.makedirs('results',exist_ok=True)
 with open('results/phase01.csv','w') as f:
  out=csv.writer(f); out.writerow(['n','seed','target','kind','parameters','relative_error','rank','seconds'])
  for n in [64,128,256]:
   for seed in range(3):
    torch.manual_seed(seed)
    targets={'random':torch.randn(n,n)/math.sqrt(n),'low_rank':torch.randn(n,8)@torch.randn(8,n)/math.sqrt(8*n),'identity':torch.eye(n)}
    x=torch.eye(n)
    for name,t in targets.items():
     for kind in ['dense','diagonal','low_rank','butterfly','monarch','kronecker','hsm']:
      torch.manual_seed(seed)
      m=Matrix(n,kind,8); opt=torch.optim.Adam(m.parameters(),lr=.02)
      start=time.perf_counter()
      for _ in range(200):
       opt.zero_grad(); loss=(m(x)-t).square().mean(); loss.backward(); opt.step()
      elapsed=time.perf_counter()-start
      with torch.no_grad():
       w=m(x); err=(w-t).norm()/t.norm(); rank=int(torch.linalg.matrix_rank(w))
      out.writerow([n,seed,name,kind,sum(p.numel() for p in m.parameters()),float(err),rank,elapsed]); f.flush()
if __name__=='__main__': main()
