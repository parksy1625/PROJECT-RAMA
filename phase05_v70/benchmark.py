import torch,torch.nn as nn,torch.nn.functional as F
import argparse,json,time
from pathlib import Path
torch.set_num_threads(2)
class N8(nn.Module):
    def __init__(self):
        super().__init__();self.a=nn.Parameter(torch.zeros(()));self.b=nn.Parameter(torch.zeros(()))
    def forward(self,z):return F.silu(z)+self.a.tanh()*z.sin()+self.b.tanh()*z.square()/(1+z.square())
class Model(nn.Module):
    def __init__(self,d,kind):
        super().__init__();self.kind=kind;self.enc=nn.Linear(64+8+1,d);self.init=nn.Linear(d,d);self.cell=nn.Sequential(nn.Linear(2*d,d),N8(),nn.Linear(d,d));self.norm=nn.LayerNorm(d);self.out=nn.Linear(d,8)
    def forward(self,x,steps):
        x=self.enc(x);s=self.init(x)
        for _ in range(steps):s=self.norm(s+self.cell(torch.cat([s,x],-1)))
        return self.out(s)
def batch(g,b,depth,task):
    if task=='pointer':
        table=torch.randint(8,(b,8),generator=g);start=torch.randint(8,(b,),generator=g);y=start.clone()
        for _ in range(depth):y=table.gather(1,y[:,None]).squeeze(1)
        x=F.one_hot(table,8).float().flatten(1)
    else:
        table=torch.randint(8,(b,8),generator=g);start=torch.randint(8,(b,),generator=g);y=start.clone()
        for i in range(depth):y=(y+table[:,i%8])%8
        x=F.one_hot(table,8).float().flatten(1)
    return torch.cat([x,F.one_hot(start,8).float(),torch.full((b,1),depth/16)],1),y
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--width',type=int);a=p.parse_args()
rows=[]
for trainsteps in [1,2,4,8]:
    torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+100);m=Model(a.width,'shared');opt=torch.optim.AdamW(m.parameters(),lr=.002);start=time.perf_counter()
    for i in range(2500):
        depth=int(torch.randint(1,9,(),generator=g));x,y=batch(g,128,depth,a.task);loss=F.cross_entropy(m(x,trainsteps),y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    trainsec=time.perf_counter()-start
    m.eval()
    with torch.no_grad():
        for depth in [1,2,4,8,12,16]:
            g2=torch.Generator().manual_seed(90000+a.seed*100+depth);x,y=batch(g2,4096,depth,a.task)
            for steps in [1,2,4,8,16]:
                start=time.perf_counter();z=m(x,steps);elapsed=time.perf_counter()-start
                row=dict(seed=a.seed,task=a.task,width=a.width,train_steps=trainsteps,infer_steps=steps,depth=depth,accuracy=(z.argmax(1)==y).float().mean().item(),loss=F.cross_entropy(z,y).item(),params=sum(p.numel() for p in m.parameters()),train_seconds=trainsec,infer_seconds=elapsed)
                rows.append(row);print('RSM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
