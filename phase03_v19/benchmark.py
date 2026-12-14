import argparse,csv,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Memory(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.e=nn.Embedding(1026,64);self.a=nn.Linear(64,32);self.b=nn.Linear(64,32);self.v=nn.Linear(64,64);self.g=nn.Linear(192,1);self.route=nn.Linear(64,4);self.context=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1));self.rel=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,1));self.mix=nn.Linear(64,32);self.tensor=nn.Linear(1024,1);self.rec=nn.GRUCell(64,64);self.rec_out=nn.Linear(64,1);self.n8=nn.Linear(192,128);self.n8out=nn.Linear(128,1);self.freq=nn.Parameter(torch.ones(8));self.phase=nn.Linear(16,1);self.prec=nn.Linear(64,1);self.second=nn.Linear(16,1);self.register_buffer('cut',torch.tensor(.5));self.threshold=nn.Parameter(torch.tensor(0.));self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,512))
 def address(self,h):
  return (F.normalize(self.a(h),dim=-1).unsqueeze(-1)*F.normalize(self.b(h),dim=-1).unsqueeze(-2)).flatten(-2)
 def init(self,B):
  return self.e.weight.new_zeros(B,4,1024,64)
 def gate(self,records):
  h=self.e(records);flat=h.flatten(-2);kind=self.kind
  if kind=='oracle':return (((records[...,0]+records[...,1])%512)==records[...,2]-512).float().unsqueeze(-1)
  if kind in ['a138','a139','a140','a141','a142','a143','a144']:
   d=(records[...,0]+records[...,1]-records[...,2]+512).float().unsqueeze(-1)
   f=d*(2*torch.pi/512)*torch.arange(1,9,device=d.device)
   if kind=='a139':f=f*self.freq
   if kind in ['a140','a143','a144']:
    ff=d*(2*torch.pi/512)*torch.arange(1,33,device=d.device)
    p=self.prec(torch.cat([ff.cos(),ff.sin()],-1))
    if kind in ['a143','a144']:p=p+self.second(torch.cat([f.cos(),f.sin()],-1))
    return p.sigmoid()
   return self.phase(torch.cat([f.cos(),f.sin()],-1)).sigmoid()
  if kind=='a130':return self.rel(torch.cat([h[...,0,:]*h[...,1,:],h[...,1,:]*h[...,2,:],h[...,0,:]*h[...,2,:]],-1)).sigmoid()
  if kind=='a131':
   a,b,c=self.mix(h).unbind(-2);return self.tensor(((a*b).unsqueeze(-1)*c.unsqueeze(-2)).flatten(-2)).sigmoid()
  if kind in ['a132','a136']:
   # Numeric inductive bias, no explicit equality test.
   d=(records[...,0]+records[...,1]-records[...,2]+512).float().unsqueeze(-1)
   f=d*(2*torch.pi/512)*torch.arange(1,9,device=d.device)*self.freq
   return self.phase(torch.cat([f.cos(),f.sin()],-1)).sigmoid()
  if kind=='a133':
   z=self.n8(flat);return self.n8out(F.silu(z)+.5*z.sin()+.5*z.square()/(1+z.square())).sigmoid()
  if kind=='a134':
   shape=h.shape[:-2];q=h.new_zeros(h[...,0,:].numel()//64,64)
   for t in range(3):q=self.rec(h[...,t,:].reshape(-1,64),q)
   return self.rec_out(q).reshape(*shape,1).sigmoid()
  return self.rel(flat).sigmoid()
 def write(self,S,records):
  h=self.e(records);k=self.address(h[:,:,1]);v=self.v(h[:,:,2]);g=self.gate(records);w=self.route(h[:,:,1]).softmax(-1)
  top=2 if self.kind in ['a108','a112'] else 1
  ix=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix));hard=hard/hard.sum(-1,keepdim=True);w=hard.detach()+w-w.detach()
  rate=g*(.25+.75*g)
  if self.kind in ['a109','a112']:rate=rate*(g>.1)
  if self.kind=='a110':rate=g
  if self.kind=='a113':rate=(records[:,:,0]==1024).unsqueeze(-1).to(g.dtype)
  if self.kind in ['a114','a115','a116','a117','a119','a120','a121','a122','a123','a124','a125','a126','a127','a128']:
   threshold=self.threshold.sigmoid() if self.kind=='a115' else .5
   soft=torch.sigmoid((g-threshold)*12);hard=(g>threshold).to(g.dtype);rate=rate*(hard.detach()+soft-soft.detach())
  if self.kind in ['a137','a138','a139','a140','a141','a142','a143','a144','oracle']:rate=(g>self.cut).to(g.dtype)
  if self.kind=='a124':rate=rate*g
  if self.kind=='a125':rate=rate*(.5+.5*g)
  B,N,D=k.shape;ch=1 if self.kind=='a106' else (16 if self.kind=='a107' else 64)
  states=[]
  for i in range(4):
   s=S[:,i];r=rate*w[:,:,i:i+1]
   if self.kind in ['a137','a138','a139','a140','a141','a142','a143','a144','oracle'] and not self.training:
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
  h=self.e(query);q=self.address(h);w=self.route(h).softmax(-1);top=2 if self.kind in ['a108','a112'] else 1
  ix=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix));hard=hard/hard.sum(-1,keepdim=True);w=hard.detach()+w-w.detach()
  return self.out(torch.einsum('bd,bkdv,bk->bv',q,S,w))
 def stream(self,S,records):
  for st in range(0,records.size(1),512):S=self.write(S,records[:,st:st+512])
  return S
 def forward(self,records,query):
  S=self.init(records.size(0));return self.read(self.write(S,records) if self.training else self.stream(S,records),query)
def batch(N,n,g,task,B=8,marked=False):
 x=torch.randint(0,1024,(B,N,3),generator=g);keys=torch.rand(B,512,generator=g).argsort(1)[:,:n];vals=torch.randint(512,(B,n),generator=g);slots=torch.rand(B,N,generator=g).argsort(1)[:,:n]
 if task=='latest':
  keys[:,1]=keys[:,0];idx=torch.where(slots[:,0]>slots[:,1],0,1).unsqueeze(1)
 else:idx=torch.randint(n,(B,1),generator=g)
 # No reserved marker: valid records obey a relational checksum.
 # Distractors share the same token ranges, but violate that relation.
 x=torch.randint(0,512,(B,N,3),generator=g);x[:,:,2]+=512
 bad=(x[:,:,0]+x[:,:,1])%512==x[:,:,2]-512
 x[:,:,0]=(x[:,:,0]+bad.long())%512
 x[:,:,0].scatter_(1,slots,(vals-keys)%512);x[:,:,1].scatter_(1,slots,keys);x[:,:,2].scatter_(1,slots,vals+512)
 if marked:x[:,:,0].scatter_(1,slots,1024)
 return x,keys.gather(1,idx).squeeze(1),vals.gather(1,idx).squeeze(1)
def evaluate(m,N,n,seed,task):
 was=m.training;m.eval()
 g=torch.Generator().manual_seed(seed);correct=0
 with torch.no_grad():
  for _ in range(16):
   x,q,y=batch(N,n,g,task,marked=m.kind=='a116');correct+=(m(x,q).argmax(-1)==y).sum().item()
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
def relation_batch(g,n,split=0):
 # Randomly permuted pair IDs, disjoint train/calibration/test sets.
 perm=torch.randperm(512*512,generator=torch.Generator().manual_seed(811))
 lo,hi=[(0,196608),(196608,229376),(229376,262144)][split]
 ids=perm[torch.randint(lo,hi,(n,),generator=g)]
 a=ids//512;b=ids%512
 y=torch.randint(2,(n,),generator=g).float()
 offset=torch.randint(1,512,(n,),generator=g)
 v=(a+b+(1-y.long())*offset)%512
 return torch.stack([a,b,v+512],-1),y
def gate_test(m,g):
 with torch.no_grad():
  x,y=relation_batch(g,262144,2);p=torch.cat([m.gate(z).squeeze(-1) for z in x.split(4096)])>m.cut
  return (p==y.bool()).float().mean().item(),p[y==1].float().mean().item(),p[y==0].float().mean().item()
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--steps',type=int,default=1500);a=p.parse_args();torch.manual_seed(a.seed);m=Memory(a.kind);g=torch.Generator().manual_seed(a.seed+100)
 opt=torch.optim.AdamW(m.parameters(),lr=.003)
 if a.kind!='oracle':
  for step in range(a.steps):
   x,y=relation_batch(g,512);prob=m.gate(x).squeeze(-1);loss=F.binary_cross_entropy(prob,y)
   if a.kind in ['a141','a144']:loss=F.binary_cross_entropy(prob,y,weight=torch.where(y==0,8.,1.))
   if a.kind in ['a140','a143','a144']:loss=loss+F.binary_cross_entropy(m.gate(torch.stack([x[:,0],x[:,1],512+(x[:,0]+x[:,1]+torch.randint(1,3,(len(x),),generator=g))%512],-1)).squeeze(-1),torch.zeros_like(y))
   opt.zero_grad();loss.backward();opt.step()
 if a.kind in ['a142','a143','a144']:
  with torch.no_grad():
   x,y=relation_batch(torch.Generator().manual_seed(a.seed+800),131072,1);p=torch.cat([m.gate(z).squeeze(-1) for z in x.split(4096)])
   m.cut.copy_(p[y==0].max())
 acc,tpr,fpr=gate_test(m,torch.Generator().manual_seed(a.seed+900));print('GATE',a.kind,a.seed,acc,tpr,fpr,flush=True)
 os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}-{a.task}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','gate_accuracy','tpr','fpr','records','pairs','retrieval','write_ms','state_bytes']);w.writerow([a.kind,a.seed,a.task,acc,tpr,fpr,0,0,'','','']);f.flush()
  if acc<.99 or tpr<.99 or fpr>.0001:print('GATE_NOT_PASSED',flush=True);return
  # Freeze the independently trained gate; train the memory on its selected records.
  opt=torch.optim.AdamW(m.parameters(),lr=.002)
  for step in range(a.steps):
   x,q,y=batch(128,64,g,a.task);loss=F.cross_entropy(m(x,q),y);ids=torch.randperm(512,generator=g)[:128];K=m.address(m.e(ids));loss=loss+10*(K@K.T-torch.eye(128)).square().mean()
   # Embedding-based gates share embeddings with memory, so freeze those too.
   opt.zero_grad();loss.backward()
   if a.kind=='a137':m.e.weight.grad=None
   opt.step()
  m.eval();checks(m)
  for N,n in [(1365,512),(21845,512),(87381,512)]:
   ac=evaluate(m,N,n,a.seed+300,a.task);x,q,y=batch(N,n,g,a.task)
   with torch.no_grad():
    t=time.perf_counter();s=m.stream(m.init(x.size(0)),x);ms=(time.perf_counter()-t)*1000
   row=[a.kind,a.seed,a.task,acc,tpr,fpr,N,n,ac,ms,s[0].numel()*s.element_size()];w.writerow(row);f.flush();print('MEMORY',*row,flush=True)
   if ac<(.90 if N==87381 else .95):break
if __name__=='__main__':main()
