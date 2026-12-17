import argparse,json,time,resource
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--width',type=int);p.add_argument('--task');a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
D=a.width;V=512
def batch(n,g,b,pairs,latest):
    keys=torch.rand(b,128,generator=g).argsort(-1)[:,:pairs]+1
    vals=torch.randint(129,257,(b,pairs),generator=g)
    x=torch.randint(257,V,(b,n),generator=g)
    x[:,:2*pairs:2]=keys;x[:,1:2*pairs:2]=vals
    if latest:
        vals=torch.randint(129,257,(b,pairs),generator=g)
        pos=n//2
        x[:,pos:pos+2*pairs:2]=keys;x[:,pos+1:pos+2*pairs:2]=vals
    q=torch.randint(pairs,(b,1),generator=g);x[:,-2]=0;x[:,-1]=keys.gather(1,q).squeeze(1)
    return x,vals.gather(1,q).squeeze(1)
class UAM(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(V,D);self.key=nn.Linear(D,D);self.value=nn.Linear(D,D);self.write=nn.Linear(2*D,1);self.mix=nn.Linear(2*D,1);self.read=nn.Linear(D,D);self.head=nn.Linear(D,V);self.norm=nn.LayerNorm(D)
    def forward(self,t,chunk=256,precision=32):
        b,n=t.shape;state=torch.zeros(b,D,D);prev=torch.zeros(b,1,D)
        for i in range(0,n-2,chunk):
            x=self.emb(t[:,i:min(i+chunk,n-2)]);z=torch.cat([prev,x[:,:-1]],1);prev=x[:,-1:]
            k=F.normalize(self.key(z),dim=-1);v=self.value(x);g=self.write(torch.cat([z,x],-1)).sigmoid()
            if a.task=='sum':state=state+k.transpose(1,2)@(g*v)
            else:
                # Exact chunk delta update via triangular solve.
                # Hybrid update: u_i=g_i*(v_i-alpha_i*k_i@S_previous).
                alpha=self.mix(torch.cat([z,x],-1)).sigmoid() if a.task=='hybrid' else torch.ones_like(g)
                ga=g*alpha
                gram=(k*ga)@k.transpose(1,2);eye=torch.eye(x.shape[1]);mat=eye+torch.tril(gram,-1)
                u=torch.linalg.solve_triangular(mat,g*v-ga*(k@state),upper=False);state=state+k.transpose(1,2)@u
            if precision==16:state=state.half().float()
            if precision==8:
                scale=state.abs().amax((-2,-1),keepdim=True).clamp_min(1e-8)/127;state=(state/scale).round().clamp(-127,127)*scale
        q=F.normalize(self.read(self.emb(t[:,-1])),dim=-1);return self.head(self.norm((q[:,None]@state).squeeze(1)))
m=UAM();opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(500+a.seed)
for step in range(4000):
    stage=min(step//1000,3);pairs=[1,4,16,32][stage];n=[32,64,128,256][stage]
    x,y=batch(n,g,8,pairs,step%2==0);loss=F.cross_entropy(m(x,64),y);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    if (step+1)%1000==0:print('STAGE',stage,loss.item(),flush=True)
m.eval();rows=[]
with torch.no_grad():
    for latest in [False,True]:
        for pairs in [8,16,32,64,128]:
            for n in [1024,4096,16384,65536,262144]:
                for precision in [32,16,8]:
                    eg=torch.Generator().manual_seed(900+n+pairs*10000+int(latest));correct=total=0;t=time.perf_counter()
                    for _ in range(8 if n<=16384 else 8):
                        x,y=batch(n,eg,2 if n<=16384 else 1,pairs,latest);correct+=(m(x,256,precision).argmax(-1)==y).sum().item();total+=len(y)
                    row=dict(kind=a.task+'-'+str(D),seed=a.seed,pairs=pairs,length=n,latest=latest,precision=precision,correct=correct,total=total,seconds=time.perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,params=sum(p.numel() for p in m.parameters()));rows.append(row);print('HAM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
