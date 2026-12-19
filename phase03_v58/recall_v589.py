"""V5.8.6: controlled associative recall, independent of prefix sensitivity."""
import os,json,time,math
import torch
import torch.nn.functional as F
from diagnostic import LM,RAMA,count,vocab
torch.set_num_threads(2)
kind=os.getenv("MODEL","rama4")
seed=int(os.getenv("SEED","0"))
mode=os.getenv("MEMORY","baseline")
steps=int(os.getenv("STEPS","1000"))
assert vocab>=49
original=RAMA.forward
def retention_forward(self,x):
    B,T,D=x.shape; h,m=self.h,self.m
    q,k,v=[a.reshape(B,T,h,m) for a in self.qkv(self.norm(x)).chunk(3,-1)]
    q=F.normalize(q,dim=-1); k=F.normalize(k,dim=-1); v=v.tanh()
    route=self.router(x).softmax(-1)
    gates=(self.gate(x).sigmoid().reshape(B,T,h,m)*route[...,None]*h).clamp(max=1)
    state=x.new_zeros(B,h,m,m); ys=[]
    for i in range(T):
        ki=k[:,i]; vi=v[:,i]
        pred=(ki[...,None,:]@state).squeeze(-2)
        # Reduce destructive updates when the existing association already agrees.
        novelty=(vi-pred).abs().mean(-1,keepdim=True).clamp(0.1,1)
        state=state+ki[...,None]*(gates[:,i]*novelty*(vi-pred))[...,None,:]
        ys.append(((q[:,i,...,None,:]@state).squeeze(-2)*route[:,i,:,None]*h).reshape(B,h*m))
    x=x+self.out(torch.stack(ys,1)); return x+self.ff(x)
def binding_forward(self,x):
    B,T,D=x.shape; h,m=self.h,self.m
    z=self.norm(x)
    q,k,v=[a.reshape(B,T,h,m) for a in self.qkv(z).chunk(3,-1)]
    # Bind preceding key to current value; use shared key/query projection.
    k=F.normalize(k,dim=-1); q=k
    v=v.tanh()
    route=self.router(x).softmax(-1)
    gate=self.gate(x).sigmoid().reshape(B,T,h,m)
    state=x.new_zeros(B,h,m,m); ys=[]
    for i in range(T):
        if i:
            ki=k[:,i-1]; vi=v[:,i]
            pred=(ki[...,None,:]@state).squeeze(-2)
            strength=(gate[:,i]*route[:,i-1,:,None]*h).clamp(max=1)
            if mode=="protected":
                strength=strength*self.write_mask[:,i,None,None]
            state=state+ki[...,None]*(strength*(vi-pred))[...,None,:]
        ys.append(((q[:,i,...,None,:]@state).squeeze(-2)*route[:,i,:,None]*h).reshape(B,h*m))
    x=x+self.out(torch.stack(ys,1)); return x+self.ff(x)
if mode=="retention": RAMA.forward=retention_forward
if mode in ("binding","protected"): RAMA.forward=binding_forward
# Explicit write protocol: marker, key, value. Marker is excluded from distractors.
# Both binding and protected receive exactly the same marked input.
original_lm=LM.forward
def marked_forward(self,t):
    if self.kind.startswith("rama"):
        mask=torch.zeros_like(t,dtype=torch.bool)
        mask[:,2:]=t[:,:-2].eq(48)
        for block in self.blocks: block.write_mask=mask
    return original_lm(self,t)
LM.forward=marked_forward
def batch(g,delay,b=8,n=8,overlap=False):
    keys=torch.rand(b,16,generator=g).argsort(1)[:,:n]
    values=torch.randint(16,32,(b,n),generator=g)
    pairs=torch.stack((torch.full_like(keys,48),keys,values),-1).flatten(1)
    filler=torch.randint(0 if overlap else 32,48,(b,delay),generator=g)
    j=torch.randint(n,(b,1),generator=g)
    return torch.cat((pairs,filler,keys.gather(1,j)),1),values.gather(1,j).squeeze(1)
torch.manual_seed(seed)
with torch.device("meta"):
    width=min(range(32,1025,16),key=lambda d:abs(count(LM(kind,d))-5000000))
m=LM(kind,width); opt=torch.optim.AdamW(m.parameters(),lr=.001)
g=torch.Generator().manual_seed(seed+100); start=time.perf_counter()
for i in range(steps):
    x,y=batch(g,[8,16,32,64][i%4],n=[4,8,16][i%3],overlap=(i%2==1))
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(m(x)[:,-1],y); assert torch.isfinite(loss)
    loss.backward(); norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1); assert torch.isfinite(norm); opt.step()
m.eval(); result={}
with torch.no_grad():
    for n in [4,8,16]:
        for overlap in [False,True]:
            for delay in [64,512,2048]:
                g=torch.Generator().manual_seed(9000+delay+n*10000+int(overlap)*100000)
                hits=0; total=0; loss=0.
                for _ in range(8):
                    x,y=batch(g,delay,8,n,overlap); logits=m(x)[:,-1]
                    hits+=int((logits.argmax(-1)==y).sum()); total+=len(y)
                    loss+=float(F.cross_entropy(logits,y,reduction="sum"))
                result[f"{n}/{int(overlap)}/{delay}"]={"accuracy":hits/total,"loss":loss/total,"n":total}
    x,_=batch(torch.Generator().manual_seed(42),32,2)
    err=float((m(x)[:,:16]-m(x[:,:16])).abs().max()); assert err<1e-4
row=dict(model=kind,memory=mode,seed=seed,parameters=count(m),steps=steps,seconds=time.perf_counter()-start,causal_error=err,recall=result,chance=1/16)
print(json.dumps(row),flush=True)
with open("recall-result.json","w") as f:json.dump(row,f)
