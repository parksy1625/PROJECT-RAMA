import argparse,csv,os,time
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
class Model(nn.Module):
 def __init__(self,m):
  super().__init__();self.m=m;self.e=nn.Embedding(1026,64);self.k=nn.Linear(64,64);self.q=nn.Linear(64,64);self.v=nn.Linear(64,64);self.g=nn.Linear(192,1);self.addr=nn.Linear(64,128);self.bank=nn.Linear(64,8 if m=='a82' else (2 if m=='a81' else 4));self.address=nn.Linear(64,{'a57':128,'a58':256,'a59':512,'a60':256,'a61':256,'a62':128,'a63':256,'a64':256}.get(m,64));self.nam=nn.Sequential(nn.Linear(64,256),nn.SiLU(),nn.Linear(256,512));self.features=nn.Linear(64,512);self.table=nn.Embedding(1026,512);self.ta=nn.Linear(64,32);self.bank_a=nn.Parameter(torch.randn(4,32)*.1);self.bank_b=nn.Parameter(torch.randn(4,32)*.1);self.v48=nn.Linear(64,48);self.o48=nn.Linear(48,64);self.mid_v=nn.Linear(64,32);self.mid_out=nn.Linear(32,64);self.small_v=nn.Linear(64,16);self.expand_v=nn.Linear(16,64);self.tb=nn.Linear(64,64);self.out=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,512))
 def encode(self,h,ids):
  m=self.m
  if m in ['a65','a71','a72']:z=self.nam(h)
  elif m=='a66':z=self.features(h).square()
  elif m=='a67':z=(h[...,:16,None]*h[...,None,16:48]).flatten(-2)
  elif m in ['a73','a74','a75','a76','a78','a79','a80','a81','a82','a83','a84','a85','a86','a87','a88','a89','a90','a91','a92','a93','a94','a95','a96','a97','a98','a99','a100','a101','a102','a103','a104']:
   a=self.ta(h);b=self.tb(h)
   if m!='a74':b=b[...,:32]
   if m in ['a87','a88']:a=a[...,:16];b=b[...,:16]
   z=(a.unsqueeze(-1)*b.unsqueeze(-2)).flatten(-2)
   if m=='a76':
    idx=z.abs().topk(64,dim=-1).indices;z=torch.zeros_like(z).scatter(-1,idx,z.gather(-1,idx))
  elif m=='a77':z=self.table(ids)
  elif m=='a68':z=self.features(h).cos()
  elif m=='a69':z=self.table(ids)
  elif m=='a70':
   z=self.table(ids);idx=z.abs().topk(16,dim=-1).indices;z=torch.zeros_like(z).scatter(-1,idx,z.gather(-1,idx))
  elif m=='oracle_address':z=F.one_hot(ids%512,512).float()
  else:z=self.address(h)
  return F.normalize(z,dim=-1)
 def forward(self,x):
  B,T=x.shape;h=self.e(x);z=h[:,2:-1:3];prev=h[:,1:-1:3];marker=h[:,:-3:3];g=self.g(torch.cat([marker,prev,z],-1)).sigmoid();k=F.normalize(self.k(prev),dim=-1);q=F.normalize(self.q(h[:,-1]),dim=-1);v=self.v(z);m=self.m
  if m in ['attention','attention_recency']:
   score=(k*q[:,None]).sum(-1)*16+g.squeeze(-1).clamp_min(1e-6).log()
   if m=='attention_recency':score=score+torch.arange(k.size(1),device=x.device)*.1
   y=(score.softmax(-1).unsqueeze(-1)*v).sum(1)
  else:
   if m in ['a57','a58','a59','a60','a61','a62','a63','a64']:
    k=self.address(prev);q=self.address(h[:,-1])
    if m in ['a60','a64']:
     def sparse(z):
      idx=z.abs().topk(16,dim=-1).indices;return torch.zeros_like(z).scatter(-1,idx,z.gather(-1,idx))
     k=sparse(k);q=sparse(q)
    k=F.normalize(k,dim=-1);q=F.normalize(q,dim=-1)
    if m=='a63':g=g/(1+k.abs().sum(-1,keepdim=True)/16)
   if m in ['a65','a66','a67','a68','a69','a70','a71','a72','a73','a74','a75','a76','a77','a78','a79','a80','a81','a82','a83','a84','a85','a86','a87','a88','a89','a90','a91','a92','a93','a94','a95','a96','a97','a98','a99','a100','a101','a102','a103','a104','oracle_address']:
    k=self.encode(prev,x[:,1:-1:3]);q=self.encode(h[:,-1],x[:,-1])
   if m=='oracle_address':g=(x[:,:-3:3]==1024).float().unsqueeze(-1)
   rate=.5*g
   if m=='oracle_address':rate=g
   if m in ['a51','a56','a64','a72','a78','a80','a81','a82','a83','a84','a85','a86','a87','a88','a89','a90','a91','a92','a93','a94','a95','a96','a97','a98','a99','a100','a101','a102','a103','a104']:rate=g*(.25+.75*g)
   def delta(k,v,rate,chunk):
    S=k.new_zeros(B,k.size(-1),v.size(-1))
    for st in range(0,k.size(1),chunk):
     K=k[:,st:st+chunk];V=v[:,st:st+chunk];R=rate[:,st:st+chunk]
     if chunk==1:
      S=S+K.transpose(1,2)@(R*(V-K@S))
     else:
      L=torch.tril((K@K.transpose(1,2))*R,diagonal=-1)
      E=torch.linalg.solve_triangular(L+torch.eye(K.size(1),device=x.device),R*(V-K@S),upper=False,unitriangular=True)
      S=S+K.transpose(1,2)@E
    return S
   chunk=1 if m=='a41' else (32 if m=='a49' else 64)
   if m in ['a97','a98','a99','a100','a101','a102','a103','a104']:
    w=self.bank(prev).softmax(-1);qw=self.bank(h[:,-1]).softmax(-1)
    def route(w):
     top=1 if m in ['a97','a99','a102'] else 2
     ix=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix))
     if m in ['a101','a104']:
      ix=w.topk(2,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix));hard=hard*torch.where(w.max(-1,keepdim=True).values>.75,F.one_hot(ix[...,0],4),torch.ones_like(w))
     hard=hard/hard.sum(-1,keepdim=True);return hard.detach()+w-w.detach(),hard
    w,hw=route(w);qw,hq=route(qw)
    vv=self.v48(z) if m=='a102' else (self.mid_v(z) if m in ['a103','a104'] else v)
    mask=hw.transpose(1,2)>0
    if not self.training:mask=mask & (hq>0).unsqueeze(-1)
    active=mask.nonzero()
    y=vv.new_zeros(B,vv.size(-1))
    if active.numel():
     group=active[:,0]*4+active[:,1];groups,counts=torch.unique_consecutive(group,return_counts=True)
     row=groups//4;bank=groups%4;N=int(counts.max());offset=counts.cumsum(0)-counts
     pos=torch.arange(len(group),device=x.device)-torch.repeat_interleave(offset,counts)
     gi=torch.repeat_interleave(torch.arange(len(groups),device=x.device),counts)
     ix=torch.zeros(len(groups),N,dtype=torch.long,device=x.device);ix[gi,pos]=active[:,2]
     valid=torch.arange(N,device=x.device)[None,:]<counts[:,None]
     K=k[row[:,None],ix];V=vv[row[:,None],ix];R=rate[row[:,None],ix]*w[row[:,None],ix,bank[:,None]].unsqueeze(-1)*valid.unsqueeze(-1)
     S=K.new_zeros(len(groups),K.size(-1),V.size(-1))
     ch=32 if m=='a98' else (min(128,max(16,2**(N.bit_length()-1))) if m=='a99' else 64)
     if m in ['a100','a104']:
      aa=F.normalize(self.ta(prev),dim=-1)[row[:,None],ix];bb=F.normalize(self.tb(prev)[...,:32],dim=-1)[row[:,None],ix]
     for st in range(0,N,ch):
      U=K[:,st:st+ch];W=V[:,st:st+ch];r=R[:,st:st+ch]
      if m in ['a100','a104']:
       A=aa[:,st:st+ch];D=bb[:,st:st+ch];gram=(A@A.transpose(1,2))*(D@D.transpose(1,2))
      else:gram=U@U.transpose(1,2)
      L=torch.tril(gram*r,diagonal=-1);E=torch.linalg.solve_triangular(L+torch.eye(U.size(1),device=x.device),r*(W-U@S),upper=False,unitriangular=True);S=S+U.transpose(1,2)@E
     yy=(q[row,None]@S).squeeze(1)*qw[row,bank,None];y=y.index_add(0,row,yy)
    if m=='a102':y=self.o48(y)
    elif m in ['a103','a104']:y=self.mid_out(y)
   elif m in ['a89','a90','a91','a92','a93','a94','a95','a96']:
    w=self.bank(prev).softmax(-1);qw=self.bank(h[:,-1]).softmax(-1);top=2 if m in ['a90','a92','a93','a95'] else 1
    def route(w):
     ix=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,ix,w.gather(-1,ix));hard=hard/hard.sum(-1,keepdim=True);return hard.detach()+w-w.detach(),hard
    w,hw=route(w);qw,hq=route(qw)
    vv=self.small_v(z) if m in ['a91','a96'] else (self.mid_v(z) if m=='a95' else v)
    if m in ['a94','a96']:rate=rate*(g>.1).to(g.dtype)
    if m=='a93':
     aa=F.normalize(self.ta(prev),dim=-1);bb=F.normalize(self.tb(prev)[...,:32],dim=-1)
    ys=[]
    for j in range(B):
     yy=vv.new_zeros(vv.size(-1))
     for i in range(4):
      if not self.training and hq[j,i]==0:continue
      mask=hw[j,:,i]>0
      if m in ['a94','a96']:mask=mask & (g[j,:,0]>.1)
      ix=mask.nonzero().flatten()
      if ix.numel()==0:continue
      K=k[j:j+1,ix];V=vv[j:j+1,ix];R=rate[j:j+1,ix]*w[j:j+1,ix,i:i+1]
      S=K.new_zeros(1,K.size(-1),V.size(-1))
      for st in range(0,K.size(1),64):
       U=K[:,st:st+64];W=V[:,st:st+64];r=R[:,st:st+64]
       if m=='a93':
        A=aa[j:j+1,ix[st:st+64]];D=bb[j:j+1,ix[st:st+64]];gram=(A@A.transpose(1,2))*(D@D.transpose(1,2))
       else:gram=U@U.transpose(1,2)
       L=torch.tril(gram*r,diagonal=-1);E=torch.linalg.solve_triangular(L+torch.eye(U.size(1),device=x.device),r*(W-U@S),upper=False,unitriangular=True);S=S+U.transpose(1,2)@E
      yy=yy+(q[j:j+1,None]@S).reshape(-1)*qw[j,i]
     ys.append(yy)
    y=torch.stack(ys)
    if m in ['a91','a96']:y=self.expand_v(y)
    elif m=='a95':y=self.mid_out(y)
   elif m in ['a81','a82','a83','a84','a85','a86','a87','a88']:
    weights=self.bank(prev).softmax(-1);qw=self.bank(h[:,-1]).softmax(-1);nb=weights.size(-1)
    if m in ['a83','a84','a88']:
     top=1 if m=='a83' else 2
     def route(w):
      idx=w.topk(top,dim=-1).indices;hard=torch.zeros_like(w).scatter(-1,idx,w.gather(-1,idx));hard=hard/hard.sum(-1,keepdim=True);return hard.detach()+w-w.detach()
     weights=route(weights);qw=route(qw)
    vv=self.small_v(z) if m in ['a86','a88'] else v
    y=0
    for i in range(nb):
     kk,qq=k,q
     if m=='a85':
      scale=(self.bank_a[i].exp()[:,None]*self.bank_b[i].exp()[None,:]).flatten();kk=F.normalize(k*scale,dim=-1);qq=F.normalize(q*scale,dim=-1)
     y=y+(qq[:,None]@delta(kk,vv,rate*weights[:,:,i:i+1],chunk)).squeeze(1)*qw[:,i:i+1]
    if m in ['a86','a88']:y=self.expand_v(y)
   elif m in ['a54','a56','a62','a64','a71','a72','a79','a80']:
    weights=self.bank(prev).softmax(-1);qw=self.bank(h[:,-1]).softmax(-1)
    y=sum((q[:,None]@delta(k,v,rate*weights[:,:,i:i+1],chunk)).squeeze(1)*qw[:,i:i+1] for i in range(4))
   elif m=='a55':
    y=.5*(q[:,None]@delta(k,v,rate,chunk)).squeeze(1)+.5*(q[:,None]@delta(k[:,-32:],v[:,-32:],rate[:,-32:],chunk)).squeeze(1)
   else:y=(q[:,None]@delta(k,v,rate,chunk)).squeeze(1)
   if m in ['a52','a56','a64']:y=y/((rate.squeeze(-1)*(k*q[:,None]).sum(-1).square()).sum(1,keepdim=True).sqrt()+.1)
  return self.out(y)
def batch(T,n,g,task,B=8):
 # T=3*blocks+1; random marked records among unmarked distractors.
 x=torch.randint(0,1024,(B,T),generator=g);keys=torch.rand(B,512,generator=g).argsort(1)[:,:n];vals=torch.randint(512,(B,n),generator=g);slots=torch.rand(B,(T-1)//3,generator=g).argsort(1)[:,:n]*3
 if task=='latest':
  keys[:,1]=keys[:,0];idx=torch.where(slots[:,0]>slots[:,1],0,1).unsqueeze(1)
 else:idx=torch.randint(n,(B,1),generator=g)
 x.scatter_(1,slots,1024);x.scatter_(1,slots+1,keys);x.scatter_(1,slots+2,vals+512);x[:,-1]=keys.gather(1,idx).squeeze(1)
 return x,vals.gather(1,idx).squeeze(1)
def evaluate(m,T,n,seed,task):
 g=torch.Generator().manual_seed(seed);a=0
 with torch.no_grad():
  for _ in range(16):
   x,y=batch(T,n,g,task);a+=float((m(x).argmax(-1)==y).float().mean())
 return a/16
def check_equivalence():
 torch.manual_seed(123);a=Model('a41');b=Model('a49');b.load_state_dict(a.state_dict());x,_=batch(127,16,torch.Generator().manual_seed(4),'latest');u=a(x);v=b(x);torch.testing.assert_close(u,v,atol=1e-5,rtol=1e-4);u.sum().backward();v.sum().backward()
 for (n,p),(n2,q) in zip(a.named_parameters(),b.named_parameters()):
  if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-4)
def main():
 check_equivalence()
 torch.manual_seed(123);old=Model('a89');new=Model('a97');new.load_state_dict(old.state_dict());old.eval();new.eval()
 with torch.no_grad():
  for T,n in [(127,16),(385,64)]:
   x,_=batch(T,n,torch.Generator().manual_seed(4),'latest');torch.testing.assert_close(old(x),new(x),atol=1e-5,rtol=1e-4)
 p=argparse.ArgumentParser();p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--steps',type=int,default=3000);a=p.parse_args();torch.manual_seed(a.seed);m=Model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=.002);
 if a.kind=='a77':
  with torch.no_grad():m.table.weight[:512].copy_(torch.eye(512))
 g=torch.Generator().manual_seed(a.seed+100);best=-1
 for step in range(1,a.steps+1):
  x,y=batch(385,64,g,a.task);opt.zero_grad();loss=F.cross_entropy(m(x),y)
  if a.kind=='a61':
   E=F.normalize(m.address(m.e.weight[:512]),dim=-1);G=E.T@E;loss=loss+.1*(G-torch.eye(G.size(0))*512/G.size(0)).square().mean()
  if a.kind in ['a75','a80','a81','a82','a83','a84','a85','a86','a87','a88','a89','a90','a91','a92','a93','a94','a95','a96','a97','a98','a99','a100','a101','a102','a103','a104']:
   ids=torch.randperm(512,generator=g)[:128];K=m.encode(m.e(ids),ids);G=K@K.T;loss=loss+10*(G-torch.eye(len(ids))).square().mean()
  loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if step%250==0:
   ac=evaluate(m,385,64,a.seed+200,a.task)
   if ac>best:best=ac;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(state);m.eval();os.makedirs('results',exist_ok=True)
 with torch.no_grad():
  ids=torch.arange(512);h=m.e(ids)
  K=m.encode(h,ids) if a.kind in ['a65','a66','a67','a68','a69','a70','a71','a72','a73','a74','a75','a76','a77','a78','a79','a80','a81','a82','a83','a84','a85','a86','a87','a88','a89','a90','a91','a92','a93','a94','a95','a96','a97','a98','a99','a100','a101','a102','a103','a104','oracle_address','a57','a58'] else F.normalize(m.k(h),dim=-1)
  s=torch.linalg.svdvals(K);p=s.square()/s.square().sum().clamp_min(1e-12);eff=float((-p*p.clamp_min(1e-12).log()).sum().exp());rank=int(torch.linalg.matrix_rank(K));G=K@K.T;off=G[~torch.eye(512,dtype=torch.bool)].abs()
  with open(f'results/{a.kind}-{a.seed}-{a.task}-rank.csv','w') as f:
   w=csv.writer(f);w.writerow(['kind','seed','task','rank','effective_rank','mean_abs_cosine','collision_gt_0.5']);w.writerow([a.kind,a.seed,a.task,rank,eff,float(off.mean()),float((off>.5).float().mean())])
  with open(f'results/{a.kind}-{a.seed}-{a.task}-sv.csv','w') as f:
   w=csv.writer(f);w.writerow(['index','singular_value']);w.writerows(enumerate(s.tolist()))
  print('ADDRESS_METRICS',a.kind,a.seed,a.task,rank,eff,float(off.mean()),float((off>.5).float().mean()),flush=True)
 with open(f'results/{a.kind}-{a.seed}-{a.task}.csv','w') as f:
  w=csv.writer(f);w.writerow(['kind','seed','task','length','pairs','accuracy','validation','forward_ms','params','active_params'])
  for T,n in [(4096,16),(4096,32),(4096,64),(4096,128),(4096,256),(4096,512),(385,64)]:
   ac=evaluate(m,T,n,a.seed+300,a.task);x,_=batch(T,n,g,a.task)
   with torch.no_grad():
    m(x);st=time.perf_counter()
    for _ in range(3):m(x)
    ms=(time.perf_counter()-st)*1000/3
   row=[a.kind,a.seed,a.task,T,n,ac,best,ms,sum(p.numel() for p in m.parameters()),sum(p.numel() for p in m.parameters() if p.grad is not None)];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
