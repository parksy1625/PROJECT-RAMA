import argparse,csv,os,time,math,resource
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
def scan(a,b):
 s=1
 while s<b.size(1):
  b=b+F.pad(a[:,s:]*b[:,:-s],(0,0,s,0))
  a=torch.cat([a[:,:s],a[:,s:]*a[:,:-s]],1)
  s*=2
 return b
class Mixer(nn.Module):
 def __init__(self,d,kind):
  super().__init__();self.kind=kind;self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.rate=nn.Parameter(torch.zeros(d));self.gate=nn.Linear(d,d)
 def forward(self,x):
  q,k,v=self.qkv(x).chunk(3,-1);B,T,D=q.shape;kind=self.kind
  if kind=='attention':y=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)[:,0]
  elif kind=='a1':
   a=q.sigmoid();y=scan(a,(1-a)*v)
  elif kind=='a2':
   a=(self.rate.sigmoid()*.49+.5).expand_as(v);y=q.sigmoid()*scan(a,(1-a)*v)+(1-q.sigmoid())*scan(a.square(),(1-a.square())*v)
  elif kind=='a6':
   a=torch.exp(-F.softplus(q)*F.softplus(self.rate));y=scan(a,(1-a)*v)*k.sigmoid()
  else:
   Q=F.elu(q)+1;K=F.elu(k)+1
   if kind=='a4':
    Q=F.normalize(q,dim=-1);K=F.normalize(k,dim=-1);S=x.new_zeros(B,D,D);ys=[]
    for t in range(T):
     kt=K[:,t];vt=v[:,t];pred=(kt[:,None,:]@S).squeeze(1);S=S+kt[:,:,None]*(vt-pred)[:,None,:]*self.gate(x[:,t]).sigmoid()[:,None,:];ys.append((Q[:,t,None,:]@S).squeeze(1))
    y=torch.stack(ys,1)
   else:
    # Chunked prefix memory: no full T x D x D tensor retained in forward output.
    S=x.new_zeros(B,D,D);Z=x.new_zeros(B,D);ys=[]
    for start in range(0,T,16):
     kk=K[:,start:start+16];qq=Q[:,start:start+16];vv=v[:,start:start+16];L=kk.size(1)
     scores=(qq@kk.transpose(-1,-2)).tril();num=qq@S+scores@vv;den=(qq@Z[:,:,None])+scores.sum(-1,keepdim=True)
     if kind=='a5':num=qq@S+scores@vv;den=qq@Z[:,:,None]+scores.sum(-1,keepdim=True)
     ys.append(num/den.clamp_min(1e-6));S=S+kk.transpose(-1,-2)@vv;Z=Z+kk.sum(1)
    y=torch.cat(ys,1)
    if kind in ['a5','a7','a8']:
     local=[]
     for start in range(0,T,16):
      end=min(start+16,T);lo=max(0,start-15);i=torch.arange(start,end);j=torch.arange(lo,end);mask=(i[:,None]>=j[None,:])&(i[:,None]-j[None,:]<16)
      local.append(F.scaled_dot_product_attention(q[:,None,start:end],k[:,None,lo:end],v[:,None,lo:end],attn_mask=mask)[ :,0])
     loc=torch.cat(local,1);g=self.gate(x).sigmoid()
     if kind=='a5':y=.5*y+.5*scan(torch.full_like(v,.95),.05*v)
     elif kind=='a7':y=g*loc+(1-g)*y
     else:y=g*loc+(1-g)*y+scan(q.sigmoid(),(1-q.sigmoid())*v)*.25
  return self.out(y)
class Block(nn.Module):
 def __init__(self,d,k):
  super().__init__();self.n=nn.LayerNorm(d);self.m=Mixer(d,k);self.n2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
 def forward(self,x):
  x=x+self.m(self.n(x));return x+self.ff(self.n2(x))
class Model(nn.Module):
 def __init__(self,k):
  super().__init__();d=32;self.e=nn.Embedding(66,d);self.p=nn.Embedding(1024,d);self.blocks=nn.Sequential(Block(d,k),Block(d,k));self.out=nn.Linear(d,64)
 def forward(self,x):return self.out(self.blocks(self.e(x)+self.p(torch.arange(x.size(1)))))
def batch(task,T,g,B=8):
 x=torch.full((B,T),64,dtype=torch.long)
 if task=='copy':
  y=torch.randint(0,64,(B,),generator=g);x[:,0]=y;x[:,-1]=65
 else:
  p=min(8,(T-1)//2);keys=torch.rand(B,32,generator=g).argsort(1)[:,:p];vals=torch.randint(32,64,(B,p),generator=g);x[:,:2*p:2]=keys;x[:,1:2*p:2]=vals;idx=torch.randint(p,(B,1),generator=g);x[:,-1]=keys.gather(1,idx).squeeze(1);y=vals.gather(1,idx).squeeze(1)
 return x,y
def main():
 p=argparse.ArgumentParser();p.add_argument('--length',type=int);p.add_argument('--seed',type=int);p.add_argument('--kind',required=True);p.add_argument('--steps',type=int,default=3000);a=p.parse_args();T=a.length
 os.makedirs('results',exist_ok=True)
 with open(f'results/{T}-{a.seed}-{a.kind}.csv','w') as f:
  w=csv.writer(f);w.writerow(['length','seed','task','kind','params','loss','accuracy','seconds','forward_ms','process_peak_rss_kib'])
  for task in ['copy','retrieval']:
   torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(a.seed+100)
   # Verify causal prefix invariance before training.
   with torch.no_grad():
    x,_=batch(task,T,g);assert torch.allclose(m(x)[:,:T//2],m(x[:,:T//2]),atol=2e-5,rtol=2e-5)
   st=time.perf_counter()
   for _ in range(a.steps):
    x,y=batch(task,T,g);opt.zero_grad();l=F.cross_entropy(m(x)[:,-1],y);l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   sec=time.perf_counter()-st;m.eval();g=torch.Generator().manual_seed(a.seed+200)
   with torch.no_grad():
    ls=ac=0
    for _ in range(64):
     x,y=batch(task,T,g);z=m(x)[:,-1];ls+=float(F.cross_entropy(z,y));ac+=float((z.argmax(-1)==y).float().mean())
    st=time.perf_counter()
    for _ in range(10):m(x)
    ms=(time.perf_counter()-st)*100
   row=[T,a.seed,task,a.kind,sum(p.numel() for p in m.parameters()),ls/64,ac/64,sec,ms,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
