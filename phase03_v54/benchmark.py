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
class Associative(nn.Module):
    def __init__(self):
        super().__init__();self.k=nn.Linear(D,32);self.v=nn.Linear(D,32);self.q=nn.Linear(D,32);self.g=nn.Linear(2*D,1);self.out=nn.Linear(32,256);self.read=nn.Linear(2*D,1);self.norm=nn.LayerNorm(32)
    def forward(self,x):
        b,n,d=x.shape;prev=F.pad(x[:,:-1],(0,0,1,0));k=F.normalize(self.k(prev),dim=-1);v=self.v(x);q=F.normalize(self.q(x),dim=-1);logits=self.g(torch.cat([prev,x],-1));g=logits.sigmoid();g=g+((g>.5).float()-g).detach();read=self.read(torch.cat([prev,x],-1)).squeeze(-1);s=x.new_zeros(b,32,32);ys=[]
        for i in range(0,n,64):
            kk=k[:,i:i+64];vv=v[:,i:i+64];qq=q[:,i:i+64];gg=g[:,i:i+64];m=kk.shape[1]
            if not self.training and not bool(gg.any()):
                ys.append(qq@s);continue
            mat=torch.eye(m)+torch.tril((kk@kk.transpose(1,2))*gg,-1)
            u=torch.linalg.solve_triangular(mat,gg*(vv-kk@s),upper=False,unitriangular=True)
            ys.append(qq@s+torch.tril(qq@kk.transpose(1,2))@u);s=s+kk.transpose(1,2)@u
        return self.out(self.norm(torch.cat(ys,1))).clamp(-12,12),logits.squeeze(-1),read
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.emb=nn.Embedding(256,D);self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256,bias=False);self.head.weight=self.emb.weight
        if kind=='transformer':
            self.att=nn.MultiheadAttention(D,4,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
        elif kind=='gru':self.gru=nn.GRU(D,D,batch_first=True);self.ff=nn.Sequential(nn.Linear(D,2),nn.GELU(),nn.Linear(2,D))
        else:
            linear=nn.Linear
            self.qkv=linear(D,3*D);self.decay=nn.Parameter(torch.tensor([2.,4.,6.,8.]) if kind.startswith('hlm') else torch.full((4,),4.0));self.gate=linear(D,D);self.mix=nn.Linear(D,4) if kind.startswith('hlm') else None;self.ff=nn.Sequential(TLinear(D,D) if kind=='hlm_ternary' else linear(D,D),N8() if kind!='delta' else nn.GELU(),TLinear(D,D) if kind=='hlm_ternary' else linear(D,D))
        if kind in ['hlm_hybrid','hlm_local','hlm_sam','hlm_imm']:
            self.local=nn.Conv1d(D,D,5,groups=D);self.fuse=nn.Linear(D,D);self.ff=nn.Sequential(nn.Linear(D,D//2),N8(),nn.Linear(D//2,D))
        if kind=='hlm_imm':
            self.assoc=Associative();self.ff=nn.Sequential(nn.Linear(D,D//2),N8(),nn.Linear(D//2,D))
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
            if self.kind in ['hlm_hybrid','hlm_local','hlm_sam','hlm_imm']:
                local=self.local(F.pad(x.transpose(1,2),(4,0))).transpose(1,2);alpha=self.fuse(x).sigmoid();memory=local if self.kind=='hlm_local' else alpha*local+(1-alpha)*memory
            x=x+memory;x=x+self.ff(x)
            base=self.head(self.norm(x))
            if self.kind=='hlm_imm':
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
def recall_batch(n,g,b=8,pairs=8):
    keys=torch.rand(b,128,generator=g).argsort(-1)[:,:pairs]+1
    vals=torch.randint(129,161,(b,pairs),generator=g)
    x=torch.randint(161,256,(b,n),generator=g)
    x[:,:2*pairs:2]=keys;x[:,1:2*pairs:2]=vals
    q=torch.randint(pairs,(b,1),generator=g);x[:,-2]=0;x[:,-1]=keys.gather(1,q).squeeze(1)
    return x,vals.gather(1,q).squeeze(1)
rows=[]
QBITS=3
for kind in {'attention':['transformer'],'recurrent':['gru'],'rama':['hlm_hybrid','hlm_imm']}[a.task]:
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
        L=[64,128,256][step%3]
        x,y=batch(train,L,g)
        if kind=='hlm_imm':
            out,wg,rg=m(x,aux=True);loss=F.cross_entropy(out.flatten(0,1),y.flatten())+F.binary_cross_entropy_with_logits(wg,torch.zeros_like(wg))+F.binary_cross_entropy_with_logits(rg,torch.zeros_like(rg))
        else:loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
        if step%2==0:
            pairs=[1,8,16,32][min(step//1000,3)];rx,ry=recall_batch(max(L,2*pairs+2),g,pairs=pairs)
            if kind=='hlm_imm':
                out,gate,read=m(rx,aux=True);target=torch.zeros_like(gate);target[:,1:2*pairs:2]=1;rt=torch.zeros_like(read);rt[:,-1]=1
                loss=loss+F.cross_entropy(out[:,-1],ry)+2*F.binary_cross_entropy_with_logits(gate,target,pos_weight=gate.new_tensor(16.))+2*F.binary_cross_entropy_with_logits(read,rt,pos_weight=read.new_tensor(64.))
            else:loss=loss+F.cross_entropy(m(rx)[:,-1],ry)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        assert torch.isfinite(loss)
    sec=time.perf_counter()-t
    with torch.no_grad():
        vx,vy=batch(val,256,torch.Generator().manual_seed(123));print('VALIDATION',kind,F.cross_entropy(m(vx).flatten(0,1),vy.flatten()).item(),flush=True)
    m.eval()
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
        for n in ([256,4096] if kind=='transformer' else [256,4096,65536]):
            eg=torch.Generator().manual_seed(900+n);correct=total=0
            for _ in range(16 if n<65536 else 32):
                rx,ry=recall_batch(n,eg,4 if n<65536 else 1)
                if kind=='hlm_imm':
                    out,wg,rg=m(rx,aux=True);truth=torch.zeros_like(wg,dtype=torch.bool);truth[:,1:16:2]=True;pred=wg>0
                    print('GATES',json.dumps(dict(length=n,write_fp=int((pred&~truth).sum()),write_fn=int((~pred&truth).sum()),read_fp=int((rg[:,:-1]>0).sum()),read_fn=int((rg[:,-1]<=0).sum()))),flush=True)
                else:out=m(rx)
                correct+=int((out[:,-1].argmax(-1)==ry).sum());total+=len(ry)
            print('JOINT_RECALL',json.dumps(dict(kind=kind,width=D,seed=a.seed,length=n,correct=correct,total=total)),flush=True)
    if kind=='hlm_imm':
        with torch.no_grad():
            xx,_=batch(test,65536,torch.Generator().manual_seed(999+65536));_,wg,rg=m(xx,aux=True)
            print('NATURAL_GATES',json.dumps(dict(seed=a.seed,width=D,tokens=xx.numel(),writes=int((wg>0).sum()),reads=int((rg>0).sum()))),flush=True)
    if kind=='hlm_imm':
        # Sparse event recurrence, carrying the previous token across chunks.
        @torch.no_grad()
        def stream_assoc(t,chunk):
            a0=m.assoc;s=torch.zeros(32,32);prev=m.emb(torch.zeros(1,dtype=torch.long))*0;last=None;writes=reads=0
            for i in range(0,t.numel(),chunk):
                x=m.emb(t[i:i+chunk]);p=torch.cat([prev,x[:-1]],0);z=torch.cat([p,x],-1);wg=a0.g(z).squeeze(-1)>0;rg=a0.read(z).squeeze(-1)>0
                events=(wg|rg).nonzero().flatten();writes+=int(wg.sum());reads+=int(rg.sum())
                for j in events.tolist():
                    if wg[j]:
                        k=F.normalize(a0.k(p[j]),dim=-1);v=a0.v(x[j]);s=s+torch.outer(k,v-k@s)
                    if rg[j]:last=a0.out(a0.norm(F.normalize(a0.q(x[j]),dim=-1)@s)).clamp(-12,12)
                prev=x[-1:]
            return s,last,writes,reads
        with torch.no_grad():
            eg=torch.Generator().manual_seed(12345+a.seed)
            rx,ry=recall_batch(256,eg,1,8);s1,l1,_,_=stream_assoc(rx[0],256);s2,l2,_,_=stream_assoc(rx[0],37)
            assert torch.allclose(s1,s2,atol=1e-5)
            assert (l1 is None and l2 is None) or (l1 is not None and l2 is not None and torch.allclose(l1,l2,atol=1e-5))
            dense,wg,rg=m.assoc(m.emb(rx));assert (l1 is None) or torch.allclose(l1,dense[0,-1],atol=1e-4) if bool(rg[0,-1]>0) else True
            print('ASSOC_STREAM_OK',flush=True)
            for n in [4096,65536,262144,1048576]:
                for pairs in [8,16,32,64,128]:
                    for mixed in [False,True]:
                        correct=writes=reads=0;start=time.perf_counter()
                        for _ in range(8):
                            rx,ry=recall_batch(n,eg,1,pairs)
                            if mixed:
                                offset=int(torch.randint(len(test),(1,),generator=eg));idx=(torch.arange(n-2*pairs-2)+offset)%len(test);rx[0,2*pairs:-2]=test[idx]
                            state,last,wc,rc=stream_assoc(rx[0],4096);writes+=wc;reads+=rc
                            # Read gate must be active at the final query, not merely an earlier event.
                            z=m.emb(rx[0,-2:]).flatten();active=bool(m.assoc.read(z)>0)
                            correct+=int(active and last is not None and int(last.argmax())==int(ry[0]))
                        print('CAPACITY',json.dumps(dict(seed=a.seed,width=D,length=n,pairs=pairs,mixed=mixed,correct=correct,total=8,writes=writes,reads=reads,seconds=time.perf_counter()-start)),flush=True)
    blob=bytearray(sum(p.numel()*4 for p in m.parameters()))
    for n in ([64,256,4096] if kind=='transformer' else [64,256,4096,16384,65536]):
        eg=torch.Generator().manual_seed(999+n);losses=[];acc=[];t=time.perf_counter()
        with torch.no_grad():
            for _ in range(1 if n>=16384 else 2 if n>=1024 else 8):
                x,y=batch(test,n,eg);z=m(x);losses.append(F.cross_entropy(z.flatten(0,1),y.flatten()).item());acc.append((z.argmax(-1)==y).float().mean().item())
        loss=sum(losses)/len(losses);row=dict(kind=kind+'-'+str(D),task=a.task,seed=a.seed,bits=str(n),loss=loss,bpb=loss/math.log(2),ppl=math.exp(loss),accuracy=sum(acc)/len(acc),params=sum(p.numel() for p in m.parameters()),packed_bytes=len(blob),train_seconds=sec,eval_seconds=time.perf_counter()-t,logical_state_bytes=(n*D*2*4 if kind=='transformer' else D*4 if kind=='gru' else 4*(D//4)**2*4+(4096 if kind=='hlm_imm' else 0)))
        rows.append(row);print('LCM',json.dumps(row),flush=True)
# Joint training uses the same language model weights for recall and natural text.
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
