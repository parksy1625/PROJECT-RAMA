import argparse,csv,os,time,math
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Model(nn.Module):
 def __init__(self,kind,d=64):
  super().__init__();self.kind=kind;self.e=nn.Embedding(66,d);self.p=nn.Embedding(1024,d);self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.bind=nn.Linear(2*d,d);self.gate=nn.Linear(d,1);self.slots=nn.Parameter(torch.randn(64,d)*.1);self.out=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,32));self.att=nn.MultiheadAttention(d,4,batch_first=True);self.norm=nn.LayerNorm(d)
 def forward(self,x):
  h=self.e(x)+self.p(torch.arange(x.size(1)));q=self.q(h[:,-1]);z=h[:,:-1];m=self.kind
  if m=='attention':
   mask=torch.ones(x.size(1),x.size(1),dtype=torch.bool).triu(1);h=h+self.att(h,h,h,attn_mask=mask,need_weights=False)[0];h=h+self.att(self.norm(h),self.norm(h),self.norm(h),attn_mask=mask,need_weights=False)[0];return self.out(h[:,-1])
  prev=F.pad(z[:,:-1],(0,0,1,0));k=self.k(prev);v=self.v(z);g=self.gate(z).sigmoid()
  if m=='a3':k=self.k(z)
  if m=='a17':
   # Oracle write mask and explicit previous-token binding, diagnostic only.
   g=((x[:,:-1]>=32)&(x[:,:-1]<64)&(F.pad(x[:,:-2],(1,0),value=65)<32)).float().unsqueeze(-1)
  if m=='a18':g=torch.ones_like(g)
  if m=='a19':
   k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1)
  elif m=='a20':k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1);v=self.bind(torch.cat([prev,z],-1))
  elif m=='a21':
   scores=torch.einsum('bd,btd->bt',F.normalize(q,dim=-1),F.normalize(k,dim=-1))*16+g.squeeze(-1).clamp_min(1e-6).log();return self.out((scores.softmax(-1).unsqueeze(-1)*v).sum(1))
  elif m in ['a22','a24']:
   k=(k@self.slots.T).softmax(-1);q=(q@self.slots.T).softmax(-1);top=k.topk(4,dim=-1).indices;k=k*torch.zeros_like(k).scatter(-1,top,1);k=k/k.sum(-1,keepdim=True).clamp_min(1e-6)
  else:k=F.elu(k)+1;q=F.elu(q)+1
  if m=='a23':v=self.bind(torch.cat([prev,z],-1))
  S=k.transpose(1,2)@(g*v);den=(q*(g*k).sum(1)).sum(-1,keepdim=True);y=(q[:,None]@S).squeeze(1)/(den.abs()+1e-5)
  if m=='a24':
   score=torch.einsum('bd,btd->bt',F.normalize(self.q(h[:,-1]),dim=-1),F.normalize(self.k(prev),dim=-1))*16+g.squeeze(-1).clamp_min(1e-6).log();y=.5*y+.5*(score.softmax(-1).unsqueeze(-1)*v).sum(1)
  return self.out(y)
def batch(T,p,g,noise=False,B=16):
 x=torch.full((B,T),64,dtype=torch.long);keys=torch.rand(B,32,generator=g).argsort(1)[:,:p];vals=torch.rand(B,32,generator=g).argsort(1)[:,:p];idx=torch.randint(p,(B,1),generator=g)
 x[:,:2*p:2]=keys;x[:,1:2*p:2]=vals+32
 if noise:x[:,2*p:-1]=torch.randint(0,64,(B,T-2*p-1),generator=g)
 x[:,-1]=keys.gather(1,idx).squeeze(1);return x,vals.gather(1,idx).squeeze(1)
def evaluate(m,T,p,seed,noise):
 g=torch.Generator().manual_seed(seed);acc=ls=0
 with torch.no_grad():
  for _ in range(32):
   x,y=batch(T,p,g,noise);z=m(x);acc+=float((z.argmax(-1)==y).float().mean());ls+=float(F.cross_entropy(z,y))
 return acc/32,ls/32
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);a=p.parse_args();os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','length','pairs','noise','steps','validation_accuracy','test_accuracy','test_loss','seconds','params','advanced'])
  for T,n,noise in [(16,2,False),(32,4,False),(64,8,False),(128,16,False),(256,32,False),(256,32,True),(1024,32,True)]:
   torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100);st=time.perf_counter();best=-1;state=None
   for step in range(1,3001):
    x,y=batch(T,n,g,noise);opt.zero_grad();l=F.cross_entropy(m(x),y);l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if step%250==0:
     ac,_=evaluate(m,T,n,a.seed+200,noise)
     if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
     if ac>=.95:break
   m.load_state_dict(state);ac,ls=evaluate(m,T,n,a.seed+300,noise);advance=best>=.95;row=[a.kind,a.seed,T,n,int(noise),step,best,ac,ls,time.perf_counter()-st,sum(p.numel() for p in m.parameters()),int(advance)];w.writerow(row);f.flush();print(*row,flush=True)
   if not advance:break
if __name__=='__main__':main()
