import argparse,json,time,math,urllib.request
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);p.add_argument('--width',type=int,required=True);a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
url='https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
raw=urllib.request.urlopen(url,timeout=60).read()
import hashlib
assert hashlib.sha256(raw).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
print('DATA_SHA256',hashlib.sha256(raw).hexdigest(),flush=True)
data=torch.tensor(list(raw),dtype=torch.long);cut=int(len(data)*.8);valcut=int(len(data)*.9);train=data[:cut];val=data[cut:valcut];test=data[valcut:]
D=a.width;L=64;B=16
import copy,struct
import numpy as np
QAT=False
class N8(nn.Module):
    def __init__(self):super().__init__();self.ab=nn.Parameter(torch.tensor([.549306,.549306]))
    def forward(self,x):return F.silu(x)+self.ab[0].tanh()*x.sin()+self.ab[1].tanh()*x.square()/(1+x.square())
class TLinear(nn.Linear):
    def forward(self,x):
        if not QAT:return F.linear(x,self.weight,self.bias)
        s=self.weight.detach().abs().amax(1,keepdim=True).clamp_min(1e-8);levels=1 if QBITS==2 else 2**(QBITS-1)-1;q=(self.weight/s*levels).round().clamp(-levels,levels)*s/levels
        return F.linear(x,self.weight+(q-self.weight).detach(),self.bias)
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.emb=nn.Embedding(256,D);self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256,bias=False);self.head.weight=self.emb.weight
        if kind=='transformer':
            self.att=nn.MultiheadAttention(D,4,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
        elif kind=='gru':self.gru=nn.GRU(D,D,batch_first=True);self.ff=nn.Sequential(nn.Linear(D,2),nn.GELU(),nn.Linear(2,D))
        else:
            linear=nn.Linear
            self.qkv=linear(D,3*D);self.decay=nn.Parameter(torch.tensor([2.,4.,6.,8.]) if kind.startswith('hlm') else torch.full((4,),4.0));self.gate=linear(D,D);self.mix=nn.Linear(D,4) if kind.startswith('hlm') else None;self.ff=nn.Sequential(TLinear(D,D) if kind=='hlm_ternary' else linear(D,D),N8() if kind!='delta' else nn.GELU(),TLinear(D,D) if kind=='hlm_ternary' else linear(D,D))
        if kind in ['hlm_hybrid','hlm_local']:
            self.local=nn.Conv1d(D,D,5,groups=D);self.fuse=nn.Linear(D,D);self.ff=nn.Sequential(nn.Linear(D,D//2),N8(),nn.Linear(D//2,D))
    def forward(self,t):
        x=self.emb(t);b,n,d=x.shape
        if self.kind=='transformer':
            pos=torch.arange(n,dtype=x.dtype)[:,None];freq=torch.exp(-math.log(10000)*torch.arange(0,D,2,dtype=x.dtype)/D);pe=torch.stack([(pos*freq).sin(),(pos*freq).cos()],-1).flatten(1);x=x+pe;z=self.norm(x);x=x+self.att(z,z,z,attn_mask=torch.ones(n,n,dtype=torch.bool).triu(1),need_weights=False)[0];x=x+self.ff(x)
        elif self.kind=='gru':x=x+self.gru(x)[0];x=x+self.ff(x)
        else:
            q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,4,D//4).unbind(2);q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1);g=self.gate(x).reshape(b,n,4,D//4).mean(-1).sigmoid();s=x.new_zeros(b,4,D//4,D//4);ys=[]
            decay=self.decay.sigmoid() if self.kind!='delta' else torch.ones_like(self.decay)
            if self.kind.startswith('hlm'):decay=decay[None,None,:]*(.98+.02*g)
            else:decay=decay[None,None,:].expand(b,n,4)
            for start in range(0,n,32):
                kk=k[:,start:start+32].transpose(1,2);qq=q[:,start:start+32].transpose(1,2);vv=v[:,start:start+32].transpose(1,2);gg=g[:,start:start+32].transpose(1,2);m=kk.shape[2]
                idx=torch.arange(m);dd=decay[:,start:start+m].transpose(1,2);logp=dd.log().cumsum(-1);power=(logp.unsqueeze(-1)-logp.unsqueeze(-2)).clamp_max(0).exp();init=logp.exp().unsqueeze(-1)
                rhs=gg.unsqueeze(-1)*(vv-init*(kk@s))
                mat=torch.eye(m)+((kk@kk.transpose(-1,-2))*power*gg.unsqueeze(-1)).tril(-1)
                u=torch.linalg.solve_triangular(mat,rhs,upper=False,unitriangular=True)
                out=init*(qq@s)+((qq@kk.transpose(-1,-2))*power).tril()@u
                s=init[:,:,-1:]*s+kk.transpose(-1,-2)@(u*(logp[:,:,-1:]-logp).exp().unsqueeze(-1))
                ys.append(out.transpose(1,2))
            out=torch.cat(ys,1)
            if self.mix is not None:out=out*self.mix(x).softmax(-1).unsqueeze(-1)*4
            memory=out.reshape(b,n,d)
            if self.kind in ['hlm_hybrid','hlm_local']:
                local=self.local(F.pad(x.transpose(1,2),(4,0))).transpose(1,2);alpha=self.fuse(x).sigmoid();memory=local if self.kind=='hlm_local' else alpha*local+(1-alpha)*memory
            x=x+memory;x=x+self.ff(x)
            return self.head(self.norm(x))
        return self.head(self.norm(x))
def batch(src,n,g):
    i=torch.randint(len(src)-n-1,(1 if n>=16384 else B,),generator=g);z=src[i[:,None]+torch.arange(n+1)];return z[:,:-1],z[:,1:]
# Independent numerical check of chunk recurrence, including gradients.
def check_chunk():
    torch.manual_seed(123)
    k=F.normalize(torch.randn(2,4,13,16,dtype=torch.float64),dim=-1).requires_grad_()
    q=torch.randn_like(k);v=torch.randn_like(k).requires_grad_()
    g=torch.rand(2,4,13,dtype=k.dtype).requires_grad_();d=(.9+.09*torch.rand_like(g)).requires_grad_()
    s0=torch.randn(2,4,16,16,dtype=k.dtype)
    s=s0;ys=[]
    for i in range(13):
        s=d[:,:,i,None,None]*s;ki=k[:,:,i];u=g[:,:,i,None]*(v[:,:,i]-(ki.unsqueeze(-2)@s).squeeze(-2));s=s+ki.unsqueeze(-1)*u.unsqueeze(-2);ys.append((q[:,:,i].unsqueeze(-2)@s).squeeze(-2))
    ref=torch.stack(ys,2);lp=d.log().cumsum(-1);power=(lp.unsqueeze(-1)-lp.unsqueeze(-2)).clamp_max(0).exp();init=lp.exp().unsqueeze(-1)
    rhs=g.unsqueeze(-1)*(v-init*(k@s0));mat=torch.eye(13,dtype=k.dtype)+((k@k.transpose(-1,-2))*power*g.unsqueeze(-1)).tril(-1)
    u=torch.linalg.solve_triangular(mat,rhs,upper=False,unitriangular=True);out=init*(q@s0)+((q@k.transpose(-1,-2))*power).tril()@u
    end=init[:,:,-1:]*s0+k.transpose(-1,-2)@(u*(lp[:,:,-1:]-lp).exp().unsqueeze(-1))
    assert torch.allclose(ref,out,atol=1e-9) and torch.allclose(s,end,atol=1e-9)
    ga=torch.autograd.grad(ref.square().sum()+s.square().sum(),(k,v,g,d),retain_graph=True);gb=torch.autograd.grad(out.square().sum()+end.square().sum(),(k,v,g,d))
    assert all(torch.allclose(x,y,atol=1e-8) for x,y in zip(ga,gb))
    print('CHUNK_EQUIVALENCE_OK',flush=True)
check_chunk()
rows=[]
def recall_batch(n,g,b=16,pairs=8):
    keys=torch.rand(b,16,generator=g).argsort(-1)[:,:pairs]+1
    vals=torch.randint(32,64,(b,pairs),generator=g)
    x=torch.randint(80,256,(b,n),generator=g)
    x[:,:2*pairs:2]=keys;x[:,1:2*pairs:2]=vals
    q=torch.randint(pairs,(b,1),generator=g);x[:,-2]=0;x[:,-1]=keys.gather(1,q).squeeze(1)
    return x,vals.gather(1,q).squeeze(1)
class AMR(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(256,D);self.key=nn.Linear(D,D);self.value=nn.Linear(D,D);self.write=nn.Linear(2*D,1);self.read=nn.Linear(D,D);self.head=nn.Linear(D,256);self.norm=nn.LayerNorm(D)
    def forward(self,t):
        x=self.emb(t);prev=F.pad(x[:,:-1],(0,0,1,0));k=F.normalize(self.key(prev),dim=-1);v=self.value(x);g=self.write(torch.cat([prev,x],-1)).sigmoid();q=F.normalize(self.read(x[:,-1]),dim=-1)
        state=k.transpose(1,2)@(g*v);return self.head(self.norm((q[:,None]@state).squeeze(1)))
for kind in {'attention':['transformer'],'recurrent':['gru'],'rama':['hlm','hlm_hybrid','amr']}[a.task]:
    torch.manual_seed(a.seed);m=AMR() if kind=='amr' else Model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(500+a.seed)
    def pred(x):
        z=m(x);return z if kind=='amr' else z[:,-1]
    for step in range(4000):
        stage=min(step//1000,3);pairs=[1,2,4,8][stage];n=[32,64,128,256][stage]
        x,y=recall_batch(n,g,pairs=pairs);loss=F.cross_entropy(pred(x),y);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (step+1)%1000==0:print('STAGE',kind,stage,loss.item(),flush=True)
    m.eval()
    with torch.no_grad():
        for pairs in [1,2,4,8]:
            for n in [64,256,1024,4096]:
                eg=torch.Generator().manual_seed(900+n+pairs*10000);correct=0;total=0
                for _ in range(16):
                    x,y=recall_batch(n,eg,b=4,pairs=pairs);correct+=(pred(x).argmax(-1)==y).sum().item();total+=len(y)
                row=dict(kind=kind+'-'+str(D),seed=a.seed,pairs=pairs,length=n,correct=correct,total=total,accuracy=correct/total,params=sum(p.numel() for p in m.parameters()));rows.append(row);print('RECALL',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
