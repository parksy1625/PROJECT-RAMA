import argparse,csv,math,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Mixer(nn.Module):
 def __init__(self,d,k):
  super().__init__();self.k=k;self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
 def forward(self,x):
  q,k,v=self.qkv(x).chunk(3,-1);T=x.size(1);kind=self.k
  if kind=='attention':
   y=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)[:,0]
  elif kind=='linear':
   q=F.elu(q)+1;k=F.elu(k)+1
   s=(k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(1)
   y=(q.unsqueeze(-2)@s).squeeze(-2)/(q*k.cumsum(1)).sum(-1,keepdim=True).clamp_min(1e-6)
  elif kind=='hierarchy':
   z=k.sigmoid()*v;y=z
   for shift in [1,2,4,8,16,32,64,128,256]:
    if shift<T:y=y+F.pad(y[:,:-shift],(0,0,shift,0))
   y=q.sigmoid()*y/torch.arange(1,T+1,device=x.device)[None,:,None]
  elif kind=='local':
   scores=q@k.transpose(-1,-2)/math.sqrt(q.size(-1));i=torch.arange(T,device=x.device);mask=(i[:,None]>=i[None,:])&(i[:,None]-i[None,:]<16)
   y=scores.masked_fill(~mask,float('-inf')).softmax(-1)@v
  else:
   h=torch.zeros_like(v[:,0]);slow=h;ys=[]
   for t in range(T):
    z=k[:,t].sigmoid()*v[:,t];g=q[:,t].sigmoid()
    if kind=='recurrent':h=g*h+(1-g)*z;y=h
    elif kind=='compressed':h=.95*h+z;y=g*h
    elif kind=='multiscale':h=.5*h+.5*z;slow=.98*slow+.02*z;y=g*h+(1-g)*slow
    else:h=g*h+(1-g)*z;slow=.98*slow+.02*z;y=h+g*slow+(1-g)*z
    ys.append(y)
   y=torch.stack(ys,1)
  return self.out(y)
class Model(nn.Module):
 def __init__(self,k):
  super().__init__();d=32;self.emb=nn.Embedding(64,d);self.pos=nn.Embedding(512,d);self.mix=Mixer(d,k);self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,d));self.out=nn.Linear(d,64)
 def forward(self,x):
  h=self.emb(x)+self.pos(torch.arange(x.size(1),device=x.device));h=h+self.mix(self.n1(h));return self.out(h+self.ff(self.n2(h)))
def batch(task,T,B,g):
 x=torch.randint(0,64,(B,T),generator=g)
 if task=='recurrence':
  for i in range(3,T):x[:,i]=(x[:,i-1]+x[:,i-3])%64
  return x[:,:-1],x[:,1:],None
 if task=='copy':
  x[:,-1]=0;return x,x[:,0],-1
 # query key in final position; unique keys and random values at start
 pairs=min(16,(T-1)//2);keys=torch.rand(B,32,generator=g).argsort(1)[:,:pairs];vals=torch.randint(32,64,(B,pairs),generator=g);x[:,0:2*pairs:2]=keys;x[:,1:2*pairs:2]=vals;idx=torch.randint(pairs,(B,1),generator=g);x[:,-1]=keys.gather(1,idx).squeeze(1);return x,vals.gather(1,idx).squeeze(1),-1
def loss(m,b):
 x,y,i=b;z=m(x);z=z if i is None else z[:,i];return F.cross_entropy(z.reshape(-1,64),y.reshape(-1)),(z.argmax(-1)==y).float().mean()
def main():
 p=argparse.ArgumentParser();p.add_argument('--length',type=int);p.add_argument('--seed',type=int);a=p.parse_args();T=a.length
 os.makedirs('results',exist_ok=True)
 with open(f'results/{T}-{a.seed}.csv','w') as f:
  w=csv.writer(f);w.writerow(['length','seed','task','model','params','loss','accuracy','train_seconds','forward_ms'])
  for task in ['recurrence','copy','retrieval']:
   for kind in ['attention','linear','recurrent','hierarchy','local','compressed','multiscale','rama']:
    torch.manual_seed(a.seed);m=Model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(a.seed+100);st=time.perf_counter()
    for _ in range(600):
     opt.zero_grad();l,_=loss(m,batch(task,T,8,g));l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    sec=time.perf_counter()-st;m.eval();g=torch.Generator().manual_seed(a.seed+200)
    with torch.no_grad():
     metrics=[loss(m,batch(task,T,8,g)) for _ in range(32)];l=sum(float(v[0]) for v in metrics)/32;acc=sum(float(v[1]) for v in metrics)/32
     x=batch(task,T,8,g)[0]
     for _ in range(3):m(x)
     st=time.perf_counter()
     for _ in range(10):m(x)
     ms=(time.perf_counter()-st)*100
    row=[T,a.seed,task,kind,sum(p.numel() for p in m.parameters()),l,acc,sec,ms];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
