import argparse,csv,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Memory(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.e=nn.Embedding(1026,64);self.a=nn.Linear(64,32);self.b=nn.Linear(64,32);self.v=nn.Linear(64,64);self.g=nn.Linear(192,1);self.route=nn.Linear(64,4);self.context=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1));self.threshold=nn.Parameter(torch.tensor(0.));self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,512))
 def address(self,h):
  return (F.normalize(self.a(h),dim=-1).unsqueeze(-1)*F.normalize(self.b(h),dim=-1).unsqueeze(-2)).flatten(-2)
 def init(self,B):
  return self.e.weight.new_zeros(B,4,1024,64)
 def gate(self,records):
  h=self.e(records).flatten(-2)
  return (self.context(h) if self.kind in ['a122','a123','a124','a125','a126','a127','a128'] else self.g(h)).sigmoid()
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
  if self.kind=='a124':rate=rate*g
  if self.kind=='a125':rate=rate*(.5+.5*g)
  B,N,D=k.shape;ch=1 if self.kind=='a106' else (16 if self.kind=='a107' else 64)
  states=[]
  for i in range(4):
   s=S[:,i];r=rate*w[:,:,i:i+1]
   if self.kind in ['a119','a120','a126','a127','a128'] and not self.training:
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
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--steps',type=int,default=1500);a=p.parse_args();torch.manual_seed(a.seed);m=Memory(a.kind);checks(m);opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(a.seed+100);best=-1
 for step in range(1,a.steps+1):
  N=(128 if step<=500 else 256 if step<=1000 else 512) if a.kind in ['a118','a120','a127','a128'] else 128;x,q,y=batch(N,64,g,a.task,marked=a.kind=='a116');opt.zero_grad();loss=F.cross_entropy(m(x,q),y);ids=torch.randperm(512,generator=g)[:128];K=m.address(m.e(ids));loss=loss+10*(K@K.T-torch.eye(128)).square().mean()
  if a.kind in ['a116','a122','a124','a125','a126','a127','a128']:
   prob=m.gate(x).squeeze(-1);target=((x[:,:,0]==1024) if a.kind=='a116' else ((x[:,:,0]+x[:,:,1])%512==x[:,:,2]-512)).float();loss=loss+F.binary_cross_entropy(prob,target)
  if a.kind=='a123':
   # Query-only supervision plus a write-budget penalty; no record labels.
   loss=loss+.1*m.gate(x).mean()
  if a.kind=='a117':
   loss=loss+.1*(K@K.T-torch.eye(128)).abs().mean()
  loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if step%250==0:
   ac=evaluate(m,128,64,a.seed+200,a.task)
   if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(state);m.eval();checks(m);os.makedirs('results',exist_ok=True)
 with open(f'results/{a.kind}-{a.seed}-{a.task}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','records','pairs','accuracy','validation','state_bytes_per_sample','write_ms','read_ms','stream_error','gate_tpr','gate_fpr'])
  tests=[(128,64),(1365,512),(5461,512),(21845,512)]
  if a.kind in ['a127','a128']:tests += [(43690,512),(87381,512)]
  for N,n in tests:
   ac=evaluate(m,N,n,a.seed+300,a.task);x,q,_=batch(N,n,g,a.task,marked=a.kind=='a116')
   with torch.no_grad():
    s=m.init(x.size(0));t=time.perf_counter();full=m.stream(s,x);wm=(time.perf_counter()-t)*1000;t=time.perf_counter();m.read(full,q);rm=(time.perf_counter()-t)*1000
    part=s
    for st in range(0,N,127):part=m.write(part,x[:,st:st+127])
    err=(full-part).abs().max().item()
   with torch.no_grad():
    prob=m.gate(x).squeeze(-1);target=(x[:,:,0]==1024) if a.kind=='a116' else ((x[:,:,0]+x[:,:,1])%512==x[:,:,2]-512);pred=prob>(m.threshold.sigmoid() if a.kind=='a115' else .5)
    tpr=pred[target].float().mean().item();fpr=pred[~target].float().mean().item()
   row=[a.kind,a.seed,a.task,N,n,ac,best,full[0].numel()*full.element_size(),wm,rm,err,tpr,fpr];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
