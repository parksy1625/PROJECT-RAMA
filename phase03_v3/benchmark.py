import argparse,csv,os,time,resource,math
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Memory(nn.Module):
 def __init__(self,d,kind):
  super().__init__();self.kind=kind;self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.gate=nn.Linear(d,d);self.slots=nn.Parameter(torch.randn(32,d)*.1)
 def forward(self,x):
  q,k,v=self.qkv(x).chunk(3,-1);B,T,D=q.shape;m=self.kind
  if m=='attention':return self.out(F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)[:,0])
  H=4 if m in ['a9','a16'] else 1;d=D//H
  q=q.reshape(B,T,H,d);k=k.reshape(B,T,H,d);v=v.reshape(B,T,H,d)
  if m in ['a10','a13']:
   q=(q.flatten(2)@self.slots.T).softmax(-1).unsqueeze(2);k=(k.flatten(2)@self.slots.T).softmax(-1).unsqueeze(2)
   if m=='a10':
    mask=k.topk(4,dim=-1).indices;z=torch.zeros_like(k).scatter(-1,mask,1);k=k*z;k=k/k.sum(-1,keepdim=True).clamp_min(1e-6)
  elif m in ['a11','a14']:
   q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1)
  else:q=F.elu(q)+1;k=F.elu(k)+1
  if m in ['a12','a16']:k=k*self.gate(x).sigmoid().mean(-1)[:,:,None,None]
  S=x.new_zeros(B,H,k.size(-1),d);Z=x.new_zeros(B,H,k.size(-1));ys=[]
  if m=='a14':
   for t in range(T):
    kt=k[:,t];vt=v[:,t];pred=torch.einsum('bhk,bhkd->bhd',kt,S);S=S+kt.unsqueeze(-1)*(vt-pred).unsqueeze(-2)*.5;ys.append(torch.einsum('bhk,bhkd->bhd',q[:,t],S))
   y=torch.stack(ys,1)
  else:
   for st in range(0,T,32):
    Q=q[:,st:st+32].transpose(1,2);K=k[:,st:st+32].transpose(1,2);V=v[:,st:st+32].transpose(1,2)
    A=(Q@K.transpose(-1,-2)).tril();num=Q@S+A@V;den=Q@Z.unsqueeze(-1)+A.sum(-1,keepdim=True)
    if m=='a11':den=den.abs()+1
    y=num/den.clamp_min(1e-6);ys.append(y.transpose(1,2));S=S+K.transpose(-1,-2)@V;Z=Z+K.sum(-2)
   y=torch.cat(ys,1)
  y=y.reshape(B,T,D)
  if m in ['a15','a16']:
   # Local causal window plus global associative state.
   loc=[]
   Q,K,V=self.qkv(x).chunk(3,-1)
   for st in range(0,T,32):
    en=min(T,st+32);lo=max(0,st-31);i=torch.arange(st,en);j=torch.arange(lo,en);mask=(i[:,None]>=j)&(i[:,None]-j<32)
    loc.append(F.scaled_dot_product_attention(Q[:,None,st:en],K[:,None,lo:en],V[:,None,lo:en],attn_mask=mask)[:,0])
   g=self.gate(x).sigmoid();y=g*torch.cat(loc,1)+(1-g)*y
  return self.out(y)
class Block(nn.Module):
 def __init__(self,d,k):
  super().__init__();self.n=nn.LayerNorm(d);self.m=Memory(d,k);self.n2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
 def forward(self,x):
  x=x+self.m(self.n(x));return x+self.ff(self.n2(x))
class Model(nn.Module):
 def __init__(self,d,k):
  super().__init__();self.e=nn.Embedding(260,d);self.p=nn.Embedding(1024,d);self.blocks=nn.Sequential(Block(d,k),Block(d,k));self.out=nn.Linear(d,128)
 def forward(self,x):return self.out(self.blocks(self.e(x)+self.p(torch.arange(x.size(1)))))
def batch(T,p,g,task,B=8):
 x=torch.full((B,T),256,dtype=torch.long)
 if task=='copy':
  y=torch.randint(128,(B,),generator=g);x[:,0]=y;x[:,-1]=257;return x,y
 keys=torch.rand(B,128,generator=g).argsort(1)[:,:p];vals=torch.rand(B,128,generator=g).argsort(1)[:,:p];idx=torch.randint(p,(B,1),generator=g)
 # Explicit pair marker and separate key/value token namespaces.
 x[:,:3*p:3]=258;x[:,1:3*p:3]=keys;x[:,2:3*p:3]=vals+128
 if task=='distractor':x[:,3*p:-2]=torch.randint(0,256,(B,T-3*p-2),generator=g)
 x[:,-2]=259;x[:,-1]=keys.gather(1,idx).squeeze(1);return x,vals.gather(1,idx).squeeze(1)
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--length',type=int);p.add_argument('--pairs',type=int);p.add_argument('--dim',type=int,default=64);p.add_argument('--steps',type=int,default=3000);a=p.parse_args()
 assert 3*a.pairs+2<=a.length
 os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}-{a.length}-{a.pairs}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','length','pairs','dim','task','params','loss','accuracy','seconds','forward_ms','peak_rss_kib'])
  for task in ['copy','retrieval','distractor']:
   torch.manual_seed(a.seed);m=Model(a.dim,a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100)
   with torch.no_grad():
    x,_=batch(a.length,a.pairs,g,task);t=a.length//2;assert torch.allclose(m(x)[:,:t],m(x[:,:t]),atol=1e-4,rtol=1e-4)
   st=time.perf_counter()
   for step in range(a.steps):
    x,y=batch(a.length,a.pairs,g,task);opt.zero_grad();l=F.cross_entropy(m(x)[:,-1],y);l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   sec=time.perf_counter()-st;m.eval();g=torch.Generator().manual_seed(a.seed+200)
   with torch.no_grad():
    ls=ac=0
    for _ in range(64):
     x,y=batch(a.length,a.pairs,g,task);z=m(x)[:,-1];ls+=float(F.cross_entropy(z,y));ac+=float((z.argmax(-1)==y).float().mean())
    st=time.perf_counter()
    for _ in range(10):m(x)
    ms=(time.perf_counter()-st)*100
   row=[a.kind,a.seed,a.length,a.pairs,a.dim,task,sum(p.numel() for p in m.parameters()),ls/64,ac/64,sec,ms,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
