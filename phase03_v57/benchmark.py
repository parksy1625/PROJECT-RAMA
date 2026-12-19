import argparse,json,time,math,urllib.request
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--banks',type=int,required=True);p.add_argument('--budget',type=int,required=True);a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
url='https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
raw=urllib.request.urlopen(url,timeout=60).read()
import hashlib
assert hashlib.sha256(raw).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
print('DATA_SHA256',hashlib.sha256(raw).hexdigest(),flush=True)
data=torch.tensor(list(raw),dtype=torch.long);cut=int(len(data)*.8);valcut=int(len(data)*.9);train=data[:cut];val=data[cut:valcut];test=data[valcut:]
D=a.width;H=a.banks;M=int(math.sqrt(a.budget*256/H));L=64;B=16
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
class Associative(nn.Module):
    def __init__(self):
        super().__init__();self.sparse=True;self.k=nn.Linear(D,M);self.v=nn.Linear(D,M);self.q=nn.Linear(D,M);self.g=nn.Linear(2*D,1);self.out=nn.Linear(M,256);self.read=nn.Linear(2*D,1);self.norm=nn.LayerNorm(M);self.groups=H//4;self.router=nn.Linear(D,self.groups);self.leaf=nn.Linear(D,H)
    def probs(self,x):
        p=self.router(x).softmax(-1);q=self.leaf(x).reshape(*x.shape[:-1],self.groups,4).softmax(-1)
        return (p.unsqueeze(-1)*q).flatten(-2)
    def route(self,x):
        p=self.router(x).softmax(-1);q=self.leaf(x).reshape(*x.shape[:-1],self.groups,4).softmax(-1)
        ph=p+(F.one_hot(p.argmax(-1),self.groups).to(p)-p).detach()
        qh=q+(F.one_hot(q.argmax(-1),4).to(q)-q).detach()
        return (ph.unsqueeze(-1)*qh).flatten(-2)
    def regularize(self,x):
        p=self.probs(x);balance=H*(p.mean(0).square().sum())-1
        k=F.normalize(self.k(x),dim=-1);sim=k@k.T;route=self.route(x);same=route@route.T;mask=1-torch.eye(len(x),device=x.device)
        orth=(sim.square()*same*mask).sum()/(same.mul(mask).sum().clamp_min(1))
        return .1*balance+.1*orth

    def stream(self,x,s,last):
        prev=torch.cat([x.new_zeros(1,D) if last is None else last,x[:-1]],0);z=torch.cat([prev,x],-1)
        wg=self.g(z).flatten();rg=self.read(z).flatten();out=x.new_zeros(len(x),256)
        for i in ((wg>0)|(rg>0)).nonzero().flatten().tolist():
            if wg[i]>0:
                h=int(self.route(prev[i]).argmax());k=F.normalize(self.k(prev[i]),dim=-1);v=self.v(x[i]);s[h]+=k[:,None]*(v-k@s[h])[None,:]
            if rg[i]>0:
                h=int(self.route(x[i]).argmax());q=F.normalize(self.q(x[i]),dim=-1);out[i]=self.out(self.norm(q@s[h])).clamp(-12,12)
        return out,wg,rg,s,x[-1:]
    def forward(self,x):
        b,n,d=x.shape
        if not self.training and self.sparse:
            z=[self.stream(xx,x.new_zeros(H,M,M),None) for xx in x];return tuple(torch.stack([v[i] for v in z]) for i in range(3))
        prev=F.pad(x[:,:-1],(0,0,1,0));z=torch.cat([prev,x],-1);k=F.normalize(self.k(prev),dim=-1);v=self.v(x);q=F.normalize(self.q(x),dim=-1)
        wg=self.g(z).squeeze(-1);rg=self.read(z).squeeze(-1);g=wg.sigmoid();g=g+((g>.5).float()-g).detach()
        wr=self.route(prev);rr=self.route(x);g=g[:,:,None]*wr;s=x.new_zeros(b,H,M,M);ys=[]
        for i in range(0,n,64):
            kk=k[:,i:i+64,None,:].transpose(1,2).expand(-1,H,-1,-1);vv=v[:,i:i+64,None,:].transpose(1,2);qq=q[:,i:i+64,None,:].transpose(1,2);gg=g[:,i:i+64].transpose(1,2).unsqueeze(-1);m=kk.shape[2]
            mat=torch.eye(m)+torch.tril((kk@kk.transpose(-1,-2))*gg,-1)
            u=torch.linalg.solve_triangular(mat,gg*(vv-kk@s),upper=False,unitriangular=True)
            y=qq@s+torch.tril(qq@kk.transpose(-1,-2))@u;s=s+kk.transpose(-1,-2)@u
            ys.append((y.transpose(1,2)*rr[:,i:i+m,:,None]).sum(2))
        return self.out(self.norm(torch.cat(ys,1))).clamp(-12,12),wg,rg
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.emb=nn.Embedding(1280,D);self.norm=nn.LayerNorm(D);
        if kind=='transformer':
            self.att=nn.MultiheadAttention(D,4,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
        elif kind=='gru':self.gru=nn.GRU(D,D,batch_first=True);self.ff=nn.Sequential(nn.Linear(D,2),nn.GELU(),nn.Linear(2,D))
        else:
            linear=nn.Linear
            self.qkv=linear(D,3*D);self.decay=nn.Parameter(torch.tensor([2.,4.,6.,8.]) if kind.startswith('hlm') else torch.full((4,),4.0));self.gate=linear(D,D);self.mix=nn.Linear(D,4) if kind.startswith('hlm') else None;self.ff=nn.Sequential(TLinear(D,D) if kind=='hlm_ternary' else linear(D,D),N8() if kind!='delta' else nn.GELU(),TLinear(D,D) if kind=='hlm_ternary' else linear(D,D))
        if kind in ['hlm_hybrid','hlm_local','hlm_sam','hlm_hbsm']:
            self.local=nn.Conv1d(D,D,5,groups=D);self.fuse=nn.Linear(D,D);self.ff=nn.Sequential(nn.Linear(D,D//2),N8(),nn.Linear(D//2,D))
        if kind=='hlm_hbsm':
            self.assoc=Associative();target=480000;current=sum(p.numel() for p in self.parameters());f=max(8,D//2+(target-current)//(2*D+1));self.ff=nn.Sequential(nn.Linear(D,f),N8(),nn.Linear(f,D))
    def forward(self,t,aux=False):
        x=self.emb(t);b,n,d=x.shape
        if self.kind=='transformer':
            pos=torch.arange(n,dtype=x.dtype)[:,None];freq=torch.exp(-math.log(10000)*torch.arange(0,D,2,dtype=x.dtype)/D);pe=torch.stack([(pos*freq).sin(),(pos*freq).cos()],-1).flatten(1);x=x+pe;z=self.norm(x);x=x+self.att(z,z,z,attn_mask=torch.ones(n,n,dtype=torch.bool).triu(1),need_weights=False)[0];x=x+self.ff(x)
        elif self.kind=='gru':x=x+self.gru(x)[0];x=x+self.ff(x)
        else:
            q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,4,D//4).unbind(2);q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1);g=self.gate(x).reshape(b,n,4,D//4).mean(-1).sigmoid();g=g+((g>.5).float()-g).detach() if self.kind=='hlm_sam' else g;s=x.new_zeros(b,4,D//4,D//4);ys=[]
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
            if self.kind in ['hlm_hybrid','hlm_local','hlm_sam','hlm_hbsm']:
                local=self.local(F.pad(x.transpose(1,2),(4,0))).transpose(1,2);alpha=self.fuse(x).sigmoid();memory=local if self.kind=='hlm_local' else alpha*local+(1-alpha)*memory
            x=x+memory;x=x+self.ff(x)
            base=F.linear(self.norm(x),self.emb.weight[:256])
            if self.kind=='hlm_hbsm':
                mem,gate,read=self.assoc(self.emb(t));p=read.sigmoid();hard=p+((p>.5).float()-p).detach();base=base+hard.unsqueeze(-1)*mem
                if aux:return base,gate,read
            return base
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
training_data=True
def recall_batch(n,g,b=8,pairs=8):
    keys=torch.rand(b,1024,generator=g).argsort(-1)[:,:pairs]+256
    vals=torch.randint(65,97,(b,pairs),generator=g)
    x=torch.randint(128,256,(b,n),generator=g)
    if n<=65536 and torch.rand((),generator=g).item()<.5:
        src=train if training_data else test
        starts=torch.randint(len(src)-n,(b,),generator=g);x=src[starts[:,None]+torch.arange(n)].clone()
    x[:,:2*pairs:2]=keys;x[:,1:2*pairs:2]=vals
    q=torch.randint(pairs,(b,1),generator=g);x[:,-2]=0;x[:,-1]=keys.gather(1,q).squeeze(1)
    return x,vals.gather(1,q).squeeze(1)
rows=[]
QBITS=3
for kind in ['hlm_hbsm']:
    QAT=False
    torch.manual_seed(a.seed);m=Model(kind)
    if kind=='hlm_gelu':m.ff[1]=nn.GELU()
    if kind=='hlm_silu':m.ff[1]=nn.SiLU()
    opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(a.seed+100)
    # Check causal behavior before training.
    with torch.no_grad():
        x,_=batch(train,32,g);z=x.clone();z[:,16:]=(z[:,16:]+1)%256;assert torch.allclose(m(x)[:,:16],m(z)[:,:16],atol=1e-5)
    g.manual_seed(a.seed+100);t=time.perf_counter()
    for step in range(4000):
        QAT=kind=='hlm_ternary' and step>=1500
        QBITS=4 if step<2250 else 2
        L=[128,256,512][step%3]
        x,y=batch(train,L,g)
        if kind=='hlm_hbsm':
            out,wg,rg=m(x,aux=True);loss=F.cross_entropy(out.flatten(0,1),y.flatten())+8*F.binary_cross_entropy_with_logits(wg,torch.zeros_like(wg))+F.binary_cross_entropy_with_logits(rg,torch.zeros_like(rg))
        else:loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
        if step%2==0:
            pairs=min([16,32,64,128][min(step//1000,3)],(L-2)//2);rx,ry=recall_batch(L,g,pairs=pairs)
            if kind=='hlm_hbsm':
                out,gate,read=m(rx,aux=True);target=torch.zeros_like(gate);target[:,1:2*pairs:2]=1;rt=torch.zeros_like(read);rt[:,-1]=1
                loss=loss+m.assoc.regularize(m.emb(rx[0,:2*pairs:2]))+F.cross_entropy(out[:,-1],ry)+2*F.binary_cross_entropy_with_logits(gate,target,pos_weight=gate.new_tensor(16.))+2*F.binary_cross_entropy_with_logits(read,rt,pos_weight=read.new_tensor(64.))
            else:loss=loss+F.cross_entropy(m(rx)[:,-1],ry)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        assert torch.isfinite(loss)
    sec=time.perf_counter()-t
    with torch.no_grad():
        vx,vy=batch(val,256,torch.Generator().manual_seed(123));print('VALIDATION',kind,F.cross_entropy(m(vx).flatten(0,1),vy.flatten()).item(),flush=True)
    m.eval();training_data=False
    with torch.no_grad():
        xx,_=batch(val,32,torch.Generator().manual_seed(42));zz=xx.clone();zz[:,16:]=(zz[:,16:]+1)%256;assert torch.allclose(m(xx)[:,:16],m(zz)[:,:16],atol=1e-5,rtol=1e-5)
    QAT=kind=='hlm_ternary'
    QBITS=2
    # Post-training quantization ablation on validation only, all FFN matrices.
    for bits in [32,8,4]:
        qm=copy.deepcopy(m)
        with torch.no_grad():
            for name,p0 in qm.named_parameters():
                if bits!=32 and name.startswith('ff.') and p0.ndim==2:
                    levels=2**(bits-1)-1;scale=p0.abs().amax(1,keepdim=True).clamp_min(1e-8);p0.copy_((p0/scale*levels).round().clamp(-levels,levels)*scale/levels)
            vx,vy=batch(val,256,torch.Generator().manual_seed(123));logits=qm(vx);print('QUANT',json.dumps(dict(kind=kind,width=D,seed=a.seed,bits=bits,loss=F.cross_entropy(logits.flatten(0,1),vy.flatten()).item(),accuracy=(logits.argmax(-1)==vy).float().mean().item())),flush=True)
    with torch.no_grad():
        if kind=='hlm_hbsm':
            rx,_=recall_batch(256,torch.Generator().manual_seed(42),4,16)
            for xx in [rx,batch(val,256,torch.Generator().manual_seed(43))[0]]:
                m.assoc.sparse=False;dense=m(xx);m.assoc.sparse=True;sparse=m(xx)
                assert torch.allclose(dense,sparse,atol=2e-4,rtol=2e-4)
            print('SPARSE_EQUIVALENCE_OK',flush=True)
        for n in [4096,65536]:
            for pairs in [64,256,512,1024]:
                eg=torch.Generator().manual_seed(900+n+100000*a.seed+pairs);correct=total=0;t0=time.perf_counter()
                for _ in range(8 if n<65536 else 8):
                    rx,ry=recall_batch(n,eg,4 if n<65536 else 1,pairs);out=m(rx)
                    correct+=int((out[:,-1].argmax(-1)==ry).sum());total+=len(ry)
                print('JOINT_RECALL',json.dumps(dict(kind=kind,width=D,banks=H,budget=a.budget,seed=a.seed,length=n,pairs=pairs,correct=correct,total=total,seconds=time.perf_counter()-t0)),flush=True)
        if kind=='hlm_hbsm':
            for n in [262144,1048576]:
                for pairs in [64,256,512,1024]:
                    eg=torch.Generator().manual_seed(900+n+100000*a.seed+pairs);correct=0;t0=time.perf_counter()
                    for _ in range(4):
                        rx,ry=recall_batch(n,eg,1,pairs);s=torch.zeros(H,M,M);last=None;pred=None
                        for i in range(0,n,4096):
                            out,wg,rg,s,last=m.assoc.stream(m.emb(rx[0,i:i+4096]),s,last)
                            if i+len(out)==n and rg[-1]>0:pred=out[-1].argmax()
                        direct=torch.zeros(1024,dtype=torch.uint8);ids=rx[0,:-1];vs=rx[0,1:];mask=(ids>=256)&(vs>=65)&(vs<97);direct[ids[mask]-256]=vs[mask].to(torch.uint8);assert int(direct[rx[0,-1]-256])==int(ry[0]);correct+=int(pred is not None and pred==ry[0])
                    print('MEMORY_ONLY',json.dumps(dict(kind=kind,width=D,seed=a.seed,length=n,pairs=pairs,correct=correct,total=4,direct_correct=4,direct_bytes=1024,seconds=time.perf_counter()-t0)),flush=True)
    if kind=='hlm_hbsm':
        with torch.no_grad():
            xx,_=batch(test,65536,torch.Generator().manual_seed(999+65536));_,wg,rg=m(xx,aux=True)
            m.assoc.sparse=False;t0=time.perf_counter();dense=m(xx);dt=time.perf_counter()-t0;m.assoc.sparse=True;t0=time.perf_counter();sparse=m(xx);st=time.perf_counter()-t0;assert torch.allclose(dense,sparse,atol=2e-4,rtol=2e-4);print('SPARSE_SPEED',json.dumps(dict(dense=dt,sparse=st,banks=H,budget=a.budget,width=D,seed=a.seed)),flush=True)
            print('NATURAL_GATES',json.dumps(dict(seed=a.seed,width=D,banks=H,budget=a.budget,tokens=xx.numel(),writes=int((wg>0).sum()),reads=int((rg>0).sum()))),flush=True)
    blob=bytearray(sum(p.numel()*4 for p in m.parameters()))
    for n in ([64,256,4096] if kind=='transformer' else [64,256,4096,16384,65536]):
        eg=torch.Generator().manual_seed(999+n);losses=[];acc=[];t=time.perf_counter()
        with torch.no_grad():
            for _ in range(1 if n>=16384 else 2 if n>=1024 else 8):
                x,y=batch(test,n,eg);z=m(x);losses.append(F.cross_entropy(z.flatten(0,1),y.flatten()).item());acc.append((z.argmax(-1)==y).float().mean().item())
        loss=sum(losses)/len(losses);row=dict(kind=kind+'-'+str(D)+'-b'+str(H)+'-k'+str(a.budget),task=a.task,seed=a.seed,bits=str(n),loss=loss,bpb=loss/math.log(2),ppl=math.exp(loss),accuracy=sum(acc)/len(acc),params=sum(p.numel() for p in m.parameters()),packed_bytes=len(blob),train_seconds=sec,eval_seconds=time.perf_counter()-t,logical_state_bytes=(n*D*2*4 if kind=='transformer' else D*4 if kind=='gru' else 4*(D//4)**2*4+(4*H*M*M if kind=='hlm_hbsm' else 0)))
        rows.append(row);print('LCM',json.dumps(row),flush=True)
# Joint training uses the same language model weights for recall and natural text.
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
