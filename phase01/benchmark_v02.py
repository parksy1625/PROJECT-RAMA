import argparse, csv, math, os, time, resource, json, platform
import torch
from torch import nn
from benchmark import Matrix
torch.set_num_threads(2)
class Hybrid(nn.Module):
 def __init__(self,n,r,parts):
  super().__init__()
  self.parts=nn.ModuleDict({k:Matrix(n,k,r) for k in parts})
 def forward(self,x):
  return sum(m(x) for m in self.parts.values())
def main():
 p=argparse.ArgumentParser(); p.add_argument('--n',type=int,required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--precision',default='float32'); p.add_argument('--steps',type=int,default=1000); a=p.parse_args()
 torch.set_default_dtype(getattr(torch,a.precision))
 n=a.n; seed=a.seed; r=8; torch.manual_seed(seed)
 x=torch.eye(n); b=math.isqrt(n)
 if n%b: b=8
 q,_=torch.linalg.qr(torch.randn(n,n))
 targets={'random':torch.randn(n,n)/math.sqrt(n),'low_rank':torch.randn(n,r)@torch.randn(r,n)/math.sqrt(r*n),'identity':x,'orthogonal':q,'circulant':torch.randn(n)[(torch.arange(n)[:,None]-torch.arange(n)[None,:])%n]/math.sqrt(n),'block':torch.block_diag(*[torch.randn(b,b)/math.sqrt(b) for _ in range(n//b)]),'structured_mix':Matrix(n,'hsm',r)(x).detach()}
 budget=n+n*(b+n//b)+2*n*r
 matched=round(budget/(2*n))
 specs=[('dense',lambda:Matrix(n,'dense',r)),('diagonal',lambda:Matrix(n,'diagonal',r)),('low_rank',lambda:Matrix(n,'low_rank',r)),('low_rank_matched',lambda:Matrix(n,'low_rank',matched)),('butterfly',lambda:Matrix(n,'butterfly',r)),('monarch',lambda:Matrix(n,'monarch',r)),('kronecker',lambda:Matrix(n,'kronecker',r)),('hsm',lambda:Matrix(n,'hsm',r)),('hsm_no_diag',lambda:Hybrid(n,r,['monarch','low_rank'])),('hsm_no_lowrank',lambda:Hybrid(n,r,['diagonal','monarch'])),('hsm_no_monarch',lambda:Hybrid(n,r,['diagonal','low_rank']))]
 os.makedirs('results',exist_ok=True)
 with open(f'results/{n}-{seed}-{a.precision}.csv','w') as f:
  out=csv.writer(f); out.writerow(['n','seed','precision','target','kind','parameters','relative_error','rank','condition','seconds','forward_ms','backward_ms','process_peak_rss_kib','steps','target_hsm_budget'])
  for name,t in targets.items():
   for kind,make in specs:
    torch.manual_seed(seed); m=make(); opt=torch.optim.Adam(m.parameters(),lr=.02)
    start=time.perf_counter()
    for _ in range(a.steps):
     opt.zero_grad(); loss=(m(x)-t).square().mean(); loss.backward(); opt.step()
    elapsed=time.perf_counter()-start
    with torch.no_grad():
     w=m(x); err=float((w-t).norm()/t.norm()); s=torch.linalg.svdvals(w); rank=int((s>s[0]*n*torch.finfo(s.dtype).eps).sum()); cond=float(s[0]/s[-1]) if s[-1]>0 else float('inf')
    batch=torch.randn(32,n); fw=bw=0
    for _ in range(10):
     opt.zero_grad(); st=time.perf_counter(); y=m(batch); mid=time.perf_counter(); y.square().mean().backward(); end=time.perf_counter(); fw+=mid-st; bw+=end-mid
    out.writerow([n,seed,a.precision,name,kind,sum(v.numel() for v in m.parameters()),err,rank,cond,elapsed,fw*100,bw*100,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,a.steps,budget]); f.flush()
    print(n,seed,name,kind,err,flush=True)
 with open(f'results/{n}-{seed}-{a.precision}.json','w') as f: json.dump({'torch':torch.__version__,'platform':platform.platform(),'threads':torch.get_num_threads(),'rss_note':'cumulative process high-water mark, not isolated per model'},f)
if __name__=='__main__': main()
