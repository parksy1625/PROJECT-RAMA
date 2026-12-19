import torch,torch.nn as nn,torch.nn.functional as F
import urllib.request,hashlib,json,time,math,os
torch.set_num_threads(2)
raw=urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",timeout=60).read()
assert hashlib.sha256(raw).hexdigest()=="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
s=raw.decode();chars=sorted(set(s));vocab=len(chars);lookup={c:i for i,c in enumerate(chars)}
data=torch.tensor([lookup[c] for c in s]);cut=int(.9*len(data));train=data[:cut];val=data[cut:]
class RAMA(nn.Module):
    def __init__(self,d,h=1,m=32):
        super().__init__();self.h=h;self.m=m;self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*h*m);self.gate=nn.Linear(d,h*m);self.router=nn.Linear(d,h);self.out=nn.Linear(h*m,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        B,T,D=x.shape;h,m=self.h,self.m
        q,k,v=[a.reshape(B,T,h,m) for a in self.qkv(self.norm(x)).chunk(3,-1)]
        q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1);v=v.tanh()
        route=self.router(x).softmax(-1);
        if os.getenv("ROUTER","learned")=="uniform":route=route*0+1/h
        gates=self.gate(x).sigmoid().reshape(B,T,h,m)*route[...,None]*h
        gates=gates.clamp(max=1);state=x.new_zeros(B,h,m,m);ys=[]
        for i in range(T):
            ki=k[:,i];qi=q[:,i];vi=v[:,i]
            pred=(ki[...,None,:]@state).squeeze(-2)
            state=state+ki[...,None]*(gates[:,i]*(vi-pred))[...,None,:]
            ys.append(((qi[...,None,:]@state).squeeze(-2)*route[:,i,:,None]*h).reshape(B,h*m))
        x=x+self.out(torch.stack(ys,1));return x+self.ff(x)
class RopeBlock(nn.Module):
    def __init__(self,d):
        super().__init__();self.n=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.o=nn.Linear(d,d);self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        B,T,D=x.shape;m=D//4
        q,k,v=[a.reshape(B,T,4,m).transpose(1,2) for a in self.qkv(self.n(x)).chunk(3,-1)]
        theta=torch.arange(T,device=x.device)[:,None]*10000**(-torch.arange(0,m,2,device=x.device)/m)
        def rot(a):
            u,w=a[...,::2],a[...,1::2]
            return torch.stack((u*theta.cos()-w*theta.sin(),u*theta.sin()+w*theta.cos()),-1).flatten(-2)
        y=F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True)
        x=x+self.o(y.transpose(1,2).reshape(B,T,D));return x+self.ff(x)
class LM(nn.Module):
    def __init__(self,kind,d):
        super().__init__();self.kind=kind;self.emb=nn.Embedding(vocab,d)
        if kind.startswith("rama"):
            h,m={"rama":(1,32),"rama64":(1,64),"rama128":(1,128),"rama4":(4,32),"rama8":(8,32)}[kind];self.blocks=nn.ModuleList([RAMA(d,h,m) for _ in range(2)])
        elif kind=="rope":self.blocks=nn.ModuleList([RopeBlock(d) for _ in range(2)])
        elif kind=="gru":self.blocks=nn.GRU(d,d,num_layers=2,batch_first=True)
        else:
            self.pos=nn.Embedding(2048,d)
            self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,4,4*d,dropout=0,batch_first=True,norm_first=True) for _ in range(2)])
        self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,vocab)
    def forward(self,t):
        x=self.emb(t)
        if self.kind=="gru":x,_=self.blocks(x)
        elif self.kind.startswith("rama") or self.kind=="rope":
            for b in self.blocks:x=b(x)
        else:
            x=x+self.pos(torch.arange(t.size(1),device=t.device));mask=torch.ones(t.size(1),t.size(1),device=t.device,dtype=torch.bool).triu(1)
            for b in self.blocks:x=b(x,src_mask=mask)
        return self.head(self.norm(x))
def count(m):return sum(p.numel() for p in m.parameters())
def batch(src,g,length=128,b=8):
    i=torch.randint(len(src)-length,(b,),generator=g);a=i[:,None]+torch.arange(length+1);return src[a[:,:-1]],src[a[:,1:]]
def run(kind,d,seed,steps):
    torch.manual_seed(seed);m=LM(kind,d);opt=torch.optim.AdamW(m.parameters(),lr=.001);g=torch.Generator().manual_seed(seed+100)
    x,_=batch(val,torch.Generator().manual_seed(7),32,2)
    with torch.no_grad():
        a=m(x);b=m(x[:,:16]);err=(a[:,:16]-b).abs().max().item();assert err<1e-4,(kind,err)
    start=time.perf_counter();losses=[];gradients=[]
    for step in range(steps):
        x,y=batch(train,g);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());assert torch.isfinite(loss)
        loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm);gradients.append(float(norm));opt.step()
        losses.append(float(loss.detach()))
    elapsed=time.perf_counter()-start;m.eval();metrics={}
    with torch.no_grad():
        for length in [128,512,2048]:
            vg=torch.Generator().manual_seed(999);ls=[]
            for _ in range(4):
                x,y=batch(val,vg,length,2);ls.append(float(F.cross_entropy(m(x).flatten(0,1),y.flatten())))
            avg=sum(ls)/len(ls);metrics[str(length)]={"loss":avg,"perplexity":math.exp(avg)}
    # Controlled prefix influence: same suffix, different prefix; not a recall accuracy test.
    influence={}
    with torch.no_grad():
        for delay in [128,512,2048,8192]:
            if kind=="rope" and delay==8192:continue
            vg=torch.Generator().manual_seed(321)
            x,_=batch(val,vg,delay,1);z=x.clone();z[:,:16]=torch.randint(vocab,(1,16),generator=vg)
            a=m(x)[:,-1];b=m(z)[:,-1]
            influence[str(delay)]=float((a-b).square().mean().sqrt())
    return dict(prefix_influence=influence,router=os.getenv("ROUTER","learned"),gradient_mean=sum(gradients)/len(gradients),gradient_max=max(gradients),kind=kind,width=d,seed=seed,parameters=count(m),steps=steps,tokens=steps*1024,train_loss=sum(losses[-20:])/len(losses[-20:]),seconds=elapsed,tokens_per_second=steps*1024/elapsed,causal_error=err,validation=metrics)
if __name__=="__main__":
    target=int(os.getenv("TARGET","1000000"));seed=int(os.getenv("SEED","0"));kind=os.getenv("MODEL","rama");steps=int(os.getenv("STEPS","1000"))
    widths=range(32,1025,16)
    # count on meta device to avoid allocating large candidate models
    with torch.device("meta"):
        d=min(widths,key=lambda w:abs(count(LM(kind,w))-target))
    row=run(kind,d,seed,steps);print(json.dumps(row),flush=True)
    with open("diagnostic-result.json","w") as f:json.dump(row,f)
