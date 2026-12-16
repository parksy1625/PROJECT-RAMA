import argparse,json,time,math,urllib.request
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
url='https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
raw=urllib.request.urlopen(url,timeout=60).read()
import hashlib
print('DATA_SHA256',hashlib.sha256(raw).hexdigest(),flush=True)
data=torch.tensor(list(raw),dtype=torch.long);cut=int(len(data)*.9);train=data[:cut];test=data[cut:]
D=64;L=64;B=16
QAT=False
class N8(nn.Module):
    def __init__(self):super().__init__();self.ab=nn.Parameter(torch.tensor([.549306,.549306]))
    def forward(self,x):return F.silu(x)+self.ab[0].tanh()*x.sin()+self.ab[1].tanh()*x.square()/(1+x.square())
class TLinear(nn.Linear):
    def forward(self,x):
        if not QAT:return F.linear(x,self.weight,self.bias)
        s=self.weight.detach().abs().amax(1,keepdim=True).clamp_min(1e-8);q=(self.weight/s).round().clamp(-1,1)*s
        return F.linear(x,self.weight+(q-self.weight).detach(),self.bias)
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.emb=nn.Embedding(256,D);self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256,bias=False);self.head.weight=self.emb.weight
        if kind=='transformer':
            self.att=nn.MultiheadAttention(D,4,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
        elif kind=='gru':self.gru=nn.GRU(D,D,batch_first=True);self.ff=nn.Sequential(nn.Linear(D,32),nn.GELU(),nn.Linear(32,D))
        else:
            linear=TLinear if kind=='rama_ternary' else nn.Linear
            self.qkv=linear(D,3*D);self.decay=nn.Parameter(torch.full((4,),4.0));self.gate=linear(D,D);self.ff=nn.Sequential(linear(D,D),N8() if kind!='delta' else nn.GELU(),linear(D,D))
    def forward(self,t):
        x=self.emb(t);b,n,d=x.shape
        if self.kind=='transformer':
            pos=torch.arange(n,dtype=x.dtype)[:,None];freq=torch.exp(-math.log(10000)*torch.arange(0,D,2,dtype=x.dtype)/D);pe=torch.stack([(pos*freq).sin(),(pos*freq).cos()],-1).flatten(1);x=x+pe;z=self.norm(x);x=x+self.att(z,z,z,attn_mask=torch.ones(n,n,dtype=torch.bool).triu(1),need_weights=False)[0];x=x+self.ff(x)
        elif self.kind=='gru':x=x+self.gru(x)[0];x=x+self.ff(x)
        else:
            q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,4,16).unbind(2);q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1);g=self.gate(x).reshape(b,n,4,16).mean(-1).sigmoid();s=x.new_zeros(b,4,16,16);ys=[]
            decay=self.decay.sigmoid() if self.kind!='delta' else torch.ones_like(self.decay)
            for start in range(0,n,32):
                kk=k[:,start:start+32].transpose(1,2);qq=q[:,start:start+32].transpose(1,2);vv=v[:,start:start+32].transpose(1,2);gg=g[:,start:start+32].transpose(1,2);m=kk.shape[2]
                idx=torch.arange(m);diff=idx[:,None]-idx[None,:];power=decay[None,:,None,None]**diff.clamp_min(0)
                init=decay[None,:,None,None]**(idx[None,None,:,None]+1)
                rhs=gg.unsqueeze(-1)*(vv-init*(kk@s))
                mat=torch.eye(m)+((kk@kk.transpose(-1,-2))*power*gg.unsqueeze(-1)).tril(-1)
                u=torch.linalg.solve_triangular(mat,rhs,upper=False,unitriangular=True)
                out=init*(qq@s)+((qq@kk.transpose(-1,-2))*power).tril()@u
                s=decay[None,:,None,None]**m*s+kk.transpose(-1,-2)@(u*(decay[None,:,None,None]**(m-1-idx[None,None,:,None])))
                ys.append(out.transpose(1,2))
            x=x+torch.cat(ys,1).reshape(b,n,d);x=x+self.ff(x)
            return self.head(self.norm(x))
            x=x+torch.stack(ys,1).reshape(b,n,d);x=x+self.ff(x)
        return self.head(self.norm(x))
def batch(src,n,g):
    i=torch.randint(len(src)-n-1,(B,),generator=g);z=src[i[:,None]+torch.arange(n+1)];return z[:,:-1],z[:,1:]
rows=[]
for kind in {'attention':['transformer'],'recurrent':['gru','delta'],'rama':['rama','rama_ternary']}[a.task]:
    QAT=False
    torch.manual_seed(a.seed);m=Model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(a.seed+100)
    # Check causal behavior before training.
    with torch.no_grad():
        x,_=batch(train,32,g);z=x.clone();z[:,16:]=(z[:,16:]+1)%256;assert torch.allclose(m(x)[:,:16],m(z)[:,:16],atol=1e-5)
    g.manual_seed(a.seed+100);t=time.perf_counter()
    for step in range(2000):
        QAT=kind=='rama_ternary' and step>=1000
        L=[64,128,256][step%3]
        x,y=batch(train,L,g);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        assert torch.isfinite(loss)
    sec=time.perf_counter()-t
    m.eval()
    QAT=kind=='rama_ternary'
    for n in [64,128,256,512,1024,4096]:
        eg=torch.Generator().manual_seed(999+n);losses=[];acc=[];t=time.perf_counter()
        with torch.no_grad():
            for _ in range(2 if n>=1024 else 8):
                x,y=batch(test,n,eg);z=m(x);losses.append(F.cross_entropy(z.flatten(0,1),y.flatten()).item());acc.append((z.argmax(-1)==y).float().mean().item())
        loss=sum(losses)/len(losses);row=dict(kind=kind,task=a.task,seed=a.seed,bits=str(n),loss=loss,bpb=loss/math.log(2),ppl=math.exp(loss),accuracy=sum(acc)/len(acc),params=sum(p.numel() for p in m.parameters()),train_seconds=sec,eval_seconds=time.perf_counter()-t,logical_state_bytes=(n*D*2*4 if kind=='transformer' else D*4 if kind=='gru' else 4*16*16*4))
        rows.append(row);print('LCM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
