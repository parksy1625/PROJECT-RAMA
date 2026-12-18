import torch,torch.nn as nn,torch.nn.functional as F
import argparse,json,time
from pathlib import Path
torch.set_num_threads(2)
class N8(nn.Module):
    def __init__(self):
        super().__init__();self.a=nn.Parameter(torch.zeros(()));self.b=nn.Parameter(torch.zeros(()))
    def forward(self,z):return F.silu(z)+self.a.tanh()*z.sin()+self.b.tanh()*z.square()/(1+z.square())
class DSM(nn.Module):
    def __init__(self,d,mode,access):
        super().__init__();self.mode=mode;self.access=access;self.enc=nn.Linear(64,d);self.init=nn.Linear(8,d);self.cell=nn.Sequential(nn.Linear(2*d+24,d),N8(),nn.Linear(d,d));self.norm=nn.LayerNorm(d);self.out=nn.Linear(d,8);self.acc=nn.Linear(8,d)
    def forward(self,table,start,steps,task):
        T=F.one_hot(table,8).float();x=self.enc(T.flatten(1));p=F.one_hot(start,8).float();h=self.init(p);ys=[]
        for t in range(steps):
            clock=F.one_hot(torch.full_like(start,t%8),8).float()
            local=T[:,t%8] if task=='modular' else torch.bmm(p[:,None,:],T).squeeze(1)
            if self.access=='global':local=torch.zeros_like(local)
            base=self.init(p) if self.mode=='reset' else h
            h=self.norm(base+self.cell(torch.cat([base+self.acc(p),x,p,clock,local],-1)))
            z=self.out(h);soft=z.softmax(-1);hard=F.one_hot(soft.argmax(-1),8).float()
            p=soft if self.mode=='soft' else hard.detach() if self.mode=='hard' else hard+soft-soft.detach()
            ys.append(z)
        return torch.stack(ys,1)
def batch(g,b,depth,task):
    table=torch.randint(8,(b,8),generator=g);start=torch.randint(8,(b,),generator=g);y=start.clone();ys=[]
    for t in range(depth):
        y=table.gather(1,y[:,None]).squeeze(1) if task=='pointer' else (y+table[:,t%8])%8
        ys.append(y)
    return table,start,torch.stack(ys,1)
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--access');a=p.parse_args();rows=[]
for mode in ['soft','hard','ste','reset']:
    torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+100);m=DSM(128,mode,a.access);opt=torch.optim.AdamW(m.parameters(),lr=.002);start=time.perf_counter()
    for i in range(4000):
        depth=int(torch.randint(1,9,(),generator=g));x,s,y=batch(g,128,depth,a.task);z=m(x,s,depth,a.task);loss=F.cross_entropy(z[:,-1],y[:,-1])+F.cross_entropy(z.reshape(-1,8),y.reshape(-1));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    trainsec=time.perf_counter()-start;m.eval()
    with torch.no_grad():
        for depth in [1,2,4,8,12,16,32,64,128,256]:
            g2=torch.Generator().manual_seed(90000+a.seed*100+depth);x,s,y=batch(g2,1024,depth,a.task);t=time.perf_counter();z=m(x,s,depth,a.task);elapsed=time.perf_counter()-t;ok=z.argmax(-1)==y
            row=dict(seed=a.seed,task=a.task,access=a.access,mode=mode,depth=depth,accuracy=ok[:,-1].float().mean().item(),trace_accuracy=ok.float().mean().item(),all_steps=ok.all(1).float().mean().item(),params=sum(p.numel() for p in m.parameters()),train_seconds=trainsec,infer_seconds=elapsed)
            rows.append(row);print('DSM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
