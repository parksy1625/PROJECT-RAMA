import argparse,csv,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Memory(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.banks={'a161':4,'a162':8,'a163':16,'a164':32,'a165':32,'a166':16,'a167':16,'a168':32}[kind];self.vdim=64;self.e=nn.Embedding(8704,64);self.a=nn.Linear(64,32);self.b=nn.Linear(64,32);self.v=nn.Linear(64,self.vdim);self.g=nn.Linear(192,1);self.route=nn.Linear(64,self.banks);self.context=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1));self.rel=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,1));self.mix=nn.Linear(64,32);self.tensor=nn.Linear(1024,1);self.rec=nn.GRUCell(64,64);self.rec_out=nn.Linear(64,1);self.n8=nn.Linear(192,128);self.n8out=nn.Linear(128,1);self.freq=nn.Parameter(torch.ones(8));self.phase=nn.Linear(16,1);self.prec=nn.Linear(64,1);self.second=nn.Linear(16,1);self.register_buffer('cut',torch.tensor(.5));self.urm=nn.ModuleDict({str(n):nn.Linear(2*n,1) for n in [64,128,256]});self.ops=nn.Embedding(5,16);self.learnop=nn.Linear(16,3);self.generic=nn.Sequential(nn.Linear(208,128),nn.SiLU(),nn.Linear(128,1));self.threshold=nn.Parameter(torch.tensor(0.));self.out=nn.Sequential(nn.Linear(self.vdim,64),nn.SiLU(),nn.Linear(64,512))
 def address(self,h):
  return (F.normalize(self.a(h),dim=-1).unsqueeze(-1)*F.normalize(self.b(h),dim=-1).unsqueeze(-2)).flatten(-2)
 def init(self,B):
  return self.e.weight.new_zeros(B,self.banks,1024,self.vdim)
 def gate(self,records):
  a,b,v,op=records.unbind(-1)
  d=relation_residual(a,b,v-8192,op)%512
  # Learned periodic classifier on the 512 possible residuals.
  if hasattr(self,'gate_lut'):return self.gate_lut[d].unsqueeze(-1)
  f=d.float().unsqueeze(-1)*(2*torch.pi/512)*torch.arange(1,257,device=d.device)
  return self.urm['256'](torch.cat([f.cos(),f.sin()],-1)).sigmoid()
 def routing(self,h,ids):
  if self.kind in ['a162','a163','a164','a165','a166','a167','a168']:return F.one_hot((ids//256 if self.kind in ['a165','a168'] else ids)%self.banks,self.banks).to(h.dtype)
  return self.route(h).softmax(-1)
 def write(self,S,records):
  h=self.e(records[...,:3]);k=self.address(h[:,:,1]);v=self.v(h[:,:,2]);g=self.gate(records);w=self.routing(h[:,:,1],records[:,:,1])
  top=2 if self.kind in ['a108','a112'] else 1
  ix=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix));hard=hard/hard.sum(-1,keepdim=True);w=hard.detach()+w-w.detach()
  rate=g*(.25+.75*g)
  if self.kind in ['a109','a112']:rate=rate*(g>.1)
  if self.kind=='a110':rate=g
  if self.kind=='a113':rate=(records[:,:,0]==1024).unsqueeze(-1).to(g.dtype)
  if self.kind in ['a114','a115','a116','a117','a119','a120','a121','a122','a123','a124','a125','a126','a127','a128']:
   threshold=self.threshold.sigmoid() if self.kind=='a115' else .5
   soft=torch.sigmoid((g-threshold)*12);hard=(g>threshold).to(g.dtype);rate=rate*(hard.detach()+soft-soft.detach())
  if self.kind in ['a161','a162','a163','a164','a165','a166','a167','a168']:rate=(g>self.cut).to(g.dtype)
  if self.kind=='a124':rate=rate*g
  if self.kind=='a125':rate=rate*(.5+.5*g)
  B,N,D=k.shape;ch=1 if self.kind=='a106' else (16 if self.kind=='a107' else 64)
  states=[]
  for i in range(self.banks):
   s=S[:,i];r=rate*w[:,:,i:i+1]
   if self.kind in ['a161','a162','a163','a164','a165','a166','a167','a168'] and not self.training:
    states_i=[]
    for j in range(B):
     ix=(r[j,:,0]!=0).nonzero().flatten();sj=s[j:j+1]
     for st in range(0,len(ix),ch):
      ids=ix[st:st+ch];K=k[j:j+1,ids];V=v[j:j+1,ids];R=r[j:j+1,ids]
      L=torch.tril((K@K.transpose(1,2))*R,diagonal=-1)
      E=torch.linalg.solve_triangular(L+torch.eye(K.size(1),device=K.device),R*(V-K@sj),upper=False,unitriangular=True);sj=sj+K.transpose(1,2)@E
     states_i.append(sj)
    states.append(torch.cat(states_i,0));continue
   for st in range(0,N,ch):
    K=k[:,st:st+ch];V=v[:,st:st+ch];R=r[:,st:st+ch]
    L=torch.tril((K@K.transpose(1,2))*R,diagonal=-1)
    E=torch.linalg.solve_triangular(L+torch.eye(K.size(1),device=K.device),R*(V-K@s),upper=False,unitriangular=True)
    s=s+K.transpose(1,2)@E
   states.append(s)
  return torch.stack(states,1)
 def read(self,S,query):
  h=self.e(query);q=self.address(h);w=self.routing(h,query);top=2 if self.kind in ['a108','a112'] else 1
  ix=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix));hard=hard/hard.sum(-1,keepdim=True);w=hard.detach()+w-w.detach()
  return self.out(torch.einsum('bd,bkdv,bk->bv',q,S,w))
 def stream(self,S,records):
  for st in range(0,records.size(1),512):S=self.write(S,records[:,st:st+512])
  return S
 def forward(self,records,query):
  S=self.init(records.size(0));return self.read(self.write(S,records) if self.training else self.stream(S,records),query)
def relation_residual(a,b,v,op):
 return torch.where(op==0,a+b-v,torch.where(op==1,a-b-v,torch.where(op==2,a-v,torch.where(op==3,torch.minimum(a,b)-v,2*a+b-v))))
def expected(a,b,op):
 return relation_residual(a,b,torch.zeros_like(a),op)%512
CAP={f'a{i}':8192 for i in range(161,169)}
def batch(N,n,g,task,B=8,marked=False,cap=8192):
 x=torch.randint(cap,(B,N,4),generator=g);x[:,:,0]%=512;x[:,:,3]%=5
 keys=torch.rand(B,cap,generator=g).argsort(1)[:,:n];slots=torch.rand(B,N,generator=g).argsort(1)[:,:n]
 if task=='latest':
  keys[:,1]=keys[:,0];idx=torch.where(slots[:,0]>slots[:,1],0,1).unsqueeze(1)
 else:idx=torch.randint(n,(B,1),generator=g)
 a,b,_,op=x.unbind(-1);v=(expected(a,b,op)+torch.randint(1,512,(B,N),generator=g))%512
 aa=torch.randint(512,(B,n),generator=g);oo=torch.randint(5,(B,n),generator=g);vals=expected(aa,keys,oo)
 x[:,:,0].scatter_(1,slots,aa);x[:,:,1].scatter_(1,slots,keys);x[:,:,3].scatter_(1,slots,oo);v.scatter_(1,slots,vals);x[:,:,2]=v+8192
 return x,keys.gather(1,idx).squeeze(1),vals.gather(1,idx).squeeze(1)
def evaluate(m,N,n,seed,task):
 was=m.training;m.eval()
 g=torch.Generator().manual_seed(seed);correct=0
 with torch.no_grad():
  for _ in range(16):
   x,q,y=batch(N,n,g,task,cap=CAP[m.kind]);correct+=(m(x,q).argmax(-1)==y).sum().item()
 m.train(was)
 return correct/128
def checks(m):
 g=torch.Generator().manual_seed(77);x,q,_=batch(35,16,g,'latest',2,marked=m.kind=='a116')
 with torch.no_grad():
  s=m.init(2);full=m.write(s,x);part=s
  for a,b in [(0,7),(7,19),(19,35)]:part=m.write(part,x[:,a:b])
  torch.testing.assert_close(full,part,atol=2e-5,rtol=2e-4)
  torch.testing.assert_close(m.read(full,q),m.read(part,q),atol=2e-5,rtol=2e-4)
  saved=part.clone();m.read(part,q);torch.testing.assert_close(saved,part,atol=0,rtol=0)
  prefix=m.write(s,x[:,:19]);changed=x.clone();changed[:,19:]=0
  torch.testing.assert_close(prefix,m.write(s,changed[:,:19]),atol=0,rtol=0)
  print('STREAM_CHECKS_PASS',flush=True)
def relation_batch(g,n,split=0,kind='a152'):
 # Randomly permuted pair IDs, disjoint train/calibration/test sets.
 perm=torch.randperm(512*512,generator=torch.Generator().manual_seed(811))
 lo,hi=[(0,196608),(196608,229376),(229376,262144)][split]
 ids=perm[torch.randint(lo,hi,(n,),generator=g)]
 a=ids//512;b=ids%512
 y=torch.randint(2,(n,),generator=g).float()
 offset=torch.randint(1,512,(n,),generator=g)
 op=torch.randint(5,(n,),generator=g)
 if kind in ['a145','a146','a147','a148']:op.zero_()
 if kind=='a151':op=torch.randint(4,(n,),generator=g) if split==0 else torch.full((n,),4)
 v=(expected(a,b,op)+(1-y.long())*offset)%512
 return torch.stack([a,b,v+8192,op],-1),y
def gate_test(m,g):
 with torch.no_grad():
  x,y=relation_batch(g,262144,2,m.kind);p=torch.cat([m.gate(z).squeeze(-1) for z in x.split(4096)])>m.cut
  return (p==y.bool()).float().mean().item(),p[y==1].float().mean().item(),p[y==0].float().mean().item()
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--steps',type=int,default=1500);a=p.parse_args();torch.manual_seed(a.seed);m=Memory(a.kind);g=torch.Generator().manual_seed(a.seed+100)
 opt=torch.optim.AdamW(m.parameters(),lr=.003)
 if a.kind!='oracle':
  for step in range(a.steps):
   x,y=relation_batch(g,512,0,a.kind);prob=m.gate(x).squeeze(-1);loss=F.binary_cross_entropy(prob,y)
   if a.kind in ['a148','a152']:
    loss=F.binary_cross_entropy(prob,y,weight=torch.where(y==0,4.,1.))
   opt.zero_grad();loss.backward();opt.step()
 if a.kind!='oracle':
  with torch.no_grad():
   x,y=relation_batch(torch.Generator().manual_seed(a.seed+800),131072,1,a.kind);p=torch.cat([m.gate(z).squeeze(-1) for z in x.split(4096)])
   m.cut.copy_(p[y==0].max())
 acc,tpr,fpr=gate_test(m,torch.Generator().manual_seed(a.seed+900));print('GATE',a.kind,a.seed,acc,tpr,fpr,flush=True)
 os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}-{a.task}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','gate_accuracy','tpr','fpr','records','pairs','retrieval','write_ms','state_bytes']);w.writerow([a.kind,a.seed,a.task,acc,tpr,fpr,0,0,'','','']);f.flush()
  if acc<.99 or tpr<.99 or fpr>.0001:print('GATE_NOT_PASSED',flush=True);return
  with torch.no_grad():
   d=torch.arange(512);z=torch.stack([d,torch.zeros_like(d),torch.full_like(d,8192),torch.zeros_like(d)],-1);m.gate_lut=m.gate(z).squeeze(-1)
  # Freeze the independently trained gate; train the memory on its selected records.
  opt=torch.optim.AdamW(m.parameters(),lr=.002)
  for step in range(a.steps):
   n=64 if a.kind not in ['a167','a168'] else (64 if step<500 else 128 if step<1000 else 256);x,q,y=batch(2*n,n,g,a.task,B=4,cap=CAP[a.kind]);loss=F.cross_entropy(m(x,q),y);ids=torch.randperm(CAP[a.kind],generator=g)[:128];K=m.address(m.e(ids));loss=loss+(40 if a.kind in ['a166','a168'] else 10)*(K@K.T-torch.eye(128)).square().mean()
   # Embedding-based gates share embeddings with memory, so freeze those too.
   opt.zero_grad();loss.backward()
   if a.kind=='a151':m.e.weight.grad=None
   opt.step()
  m.eval();checks(m)
  for N,n in [(max(1365,CAP[a.kind]),CAP[a.kind]),(21845,CAP[a.kind]),(250000,CAP[a.kind])]:
   ac=evaluate(m,N,n,a.seed+300,a.task);x,q,y=batch(N,n,g,a.task,cap=CAP[a.kind])
   with torch.no_grad():
    t=time.perf_counter();s=m.stream(m.init(x.size(0)),x);ms=(time.perf_counter()-t)*1000
   row=[a.kind,a.seed,a.task,acc,tpr,fpr,N,n,ac,ms,s[0].numel()*s.element_size()];w.writerow(row);f.flush();print('MEMORY',*row,flush=True)
   # Always measure all lengths, including failures.
if __name__=='__main__':main()
