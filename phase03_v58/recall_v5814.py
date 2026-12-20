"""V5.8.14: bounded exact token cache and learned continuous memory fusion."""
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
    qraw=q
    k=F.normalize(k,dim=-1); q=k
    v=v.tanh()
    route=self.router(x).softmax(-1)
    gate=self.gate(x).sigmoid().reshape(B,T,h,m)
    if mode in ("adaptive","adaptive_aux","context","context_aux","discrete","hybrid"):
        # Reuse unused query projection; causal two-token history.
        score=qraw.mean((-1,-2))
        prev=F.pad(score[:,:-1],(1,0))
        prev2=F.pad(score[:,:-2],(2,0)) if T>=2 else torch.zeros_like(score)
        logits=score+prev+prev2
        # Separate temporal roles using existing projection channels.
        logits=qraw[...,0].mean(-1)+F.pad(qraw[:,:-1,:,1].mean(-1),(1,0))+ (F.pad(qraw[:,:-2,:,2].mean(-1),(2,0)) if T>=2 else torch.zeros_like(score))
        if T>=3:
            logits=logits+F.pad(qraw[:,:-3,:,5].mean(-1),(3,0))
        if mode in ("context","context_aux","discrete","hybrid"):
            # Causal evidence accumulator; no extra trainable parameters.
            evidence=qraw[...,3].mean(-1)
            decay=qraw[...,4].mean(-1).sigmoid()
            ctx=torch.zeros_like(evidence[:,0]); history=[]
            for t in range(T):
                history.append(ctx)
                ctx=decay[:,t]*ctx+(1-decay[:,t])*evidence[:,t]
            logits=logits+torch.stack(history,1)
        soft=logits.sigmoid()
        hard=(soft>=0.5).to(soft.dtype)
        write=hard+soft-soft.detach() if self.training else hard
        self.write_logits=logits
    state=x.new_zeros(B,h,m,m); ys=[]
    for i in range(T):
        if i>=2:
            ki=k[:,i-2]; vi=v[:,i]
            pred=(ki[...,None,:]@state).squeeze(-2)
            strength=(gate[:,i]*route[:,i-2,:,None]*h).clamp(max=1)
            if mode=="protected":
                strength=strength*self.write_mask[:,i,None,None]
            if mode in ("adaptive","adaptive_aux","context","context_aux","discrete","hybrid"):
                strength=strength*write[:,i,None,None]
            state=state+ki[...,None]*(strength*(vi-pred))[...,None,:]
        ys.append(((q[:,i,...,None,:]@state).squeeze(-2)*route[:,i,:,None]*h).reshape(B,h*m))
    x=x+self.out(torch.stack(ys,1)); return x+self.ff(x)
if mode=="retention": RAMA.forward=retention_forward
if mode in ("binding","protected","adaptive","adaptive_aux","context","context_aux","discrete","hybrid"): RAMA.forward=binding_forward
# No marker token. Position oracle used only for protected control and auxiliary labels.
# Adaptive recall-only does not consume the oracle.
original_lm=LM.forward
def marked_forward(self,t):
    if self.kind.startswith("rama"):
        mask=torch.zeros_like(t,dtype=torch.bool)
        mask=active_mask[:,:t.shape[1]]
        for block in self.blocks: block.write_mask=mask
    return original_lm(self,t)
LM.forward=marked_forward
# Exact cache is independent of the matrix state; no oracle at inference.
# Cache capacity 8, FIFO replacement, latest accepted value wins.
class HybridLM(torch.nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.core=LM(kind,width)
        self.mix=torch.nn.Linear(vocab,1)
    @property
    def blocks(self): return self.core.blocks
    def forward(self,t):
        logits=self.core(t)
        B,T=t.shape
        gate=self.blocks[0].write_logits
        cache=t.new_full((B,8),-1)
        vals=t.new_zeros(B,8)
        ptr=t.new_zeros(B)
        rows=torch.arange(B,device=t.device)
        outputs=[]
        for i in range(T):
            if i>=2:
                key=t[:,i-2]; val=t[:,i]
                accept=(gate[:,i]>=0)
                match=cache==key[:,None]
                slot=torch.where(match.any(1),match.long().argmax(1),ptr)
                old=cache[rows,slot]
                cache=cache.clone(); vals=vals.clone()
                cache[rows,slot]=torch.where(accept,key,old)
                vals[rows,slot]=torch.where(accept,val,vals[rows,slot])
                ptr=(ptr+(accept&~match.any(1)).long())%8
            hit=cache==t[:,i,None]
            found=hit.any(1)
            value=vals[rows,hit.long().argmax(1)]
            exact=F.one_hot(value,vocab).to(logits.dtype)*16
            base=logits[:,i]
            if mode=="discrete":
                out=torch.where(found[:,None],exact,torch.zeros_like(base))
                # Keep gate training through auxiliary loss; no recall gradient.
                out=out+base*0
            elif mode=="hybrid":
                alpha=self.mix(base).sigmoid()*found[:,None]
                out=(1-alpha)*base+alpha*exact
            else: out=base
            outputs.append(out)
        return torch.stack(outputs,1)

# Word vocabulary: 0..15 person names, 16..31 colors, 32 fact, 33 confirmed,
# 34 imagine, 35 suppose, 36 is, 37 query, 38 color, 39 of,
# 40..47 neutral words. Each record: [context, person, is, color].
# Query: [query, color, of, person]. Held-out context ordering is not claimed.
def batch(g,delay,b=8,n=8,overlap=False):
    global active_mask
    keys=torch.rand(b,16,generator=g).argsort(1)[:,:n]
    values=torch.randint(16,32,(b,n),generator=g)
    # Interleave factual and hypothetical records at randomized positions.
    d=max(1,delay//4)
    dk=torch.randint(0,16,(b,d),generator=g) if overlap else torch.randint(40,48,(b,d),generator=g)
    dv=torch.randint(16,32,(b,d),generator=g)
    fact=torch.stack((torch.randint(32,34,(b,n),generator=g),keys,torch.full_like(keys,36),values),-1)
    noise=torch.stack((torch.randint(34,36,(b,d),generator=g),dk,torch.full_like(dk,36),dv),-1)
    # Randomize prefix records, then append distractors to guarantee a long retention gap.
    order=torch.rand(b,n+d,generator=g).argsort(1)
    records=torch.cat((fact,noise),1).gather(1,order[...,None].expand(-1,-1,4))
    tail=noise
    j=torch.randint(n,(b,1),generator=g)
    query=torch.cat((torch.full((b,1),37),torch.full((b,1),38),torch.full((b,1),39),keys.gather(1,j)),1)
    x=torch.cat((records.flatten(1),tail.flatten(1),query),1)
    active_mask=torch.zeros_like(x,dtype=torch.bool)
    active_mask[:,3:4*(n+d):4]=order<n
    return x,values.gather(1,j).squeeze(1)
torch.manual_seed(seed)
with torch.device("meta"):
    width=min(range(32,1025,16),key=lambda d:abs(count(LM(kind,d))-5000000))
m=HybridLM(kind,width) if mode in ("discrete","hybrid") else LM(kind,width); opt=torch.optim.AdamW(m.parameters(),lr=.001)
g=torch.Generator().manual_seed(seed+100); start=time.perf_counter()
for i in range(steps):
    x,y=batch(g,[8,16,32,64][i%4],n=[4,8,16][i%3],overlap=((i//12)%2==1))
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(m(x)[:,-1],y)
    if mode in ("adaptive_aux","context_aux","discrete","hybrid"):
        loss=loss+0.5*sum(F.binary_cross_entropy_with_logits(b.write_logits[:,2:],b.write_mask[:,2:].float()) for b in m.blocks)/len(m.blocks)
    if mode in ("context","context_aux","discrete","hybrid"):
        loss=loss+0.05*sum(b.write_logits.sigmoid().mean() for b in m.blocks)/len(m.blocks)
    assert torch.isfinite(loss)
    loss.backward(); norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1); assert torch.isfinite(norm); opt.step()
m.eval(); result={}; gate_stats={}
with torch.no_grad():
    for n in [4,8,16]:
        for overlap in [False,True]:
            for delay in [64,512,2048]:
                g=torch.Generator().manual_seed(9000+delay+n*10000+int(overlap)*100000)
                hits=0; total=0; loss=0.; tp=fp=fn=tn=0
                for _ in range(8):
                    x,y=batch(g,delay,8,n,overlap); logits=m(x)[:,-1]
                    hits+=int((logits.argmax(-1)==y).sum()); total+=len(y)
                    if mode in ("adaptive","adaptive_aux","context","context_aux","discrete","hybrid"):
                        for block in m.blocks:
                            pred=block.write_logits[:,2:]>=0; truth=block.write_mask[:,2:]
                            tp+=int((pred&truth).sum()); fp+=int((pred&~truth).sum())
                            fn+=int((~pred&truth).sum()); tn+=int((~pred&~truth).sum())
                    loss+=float(F.cross_entropy(logits,y,reduction="sum"))
                result[f"{n}/{int(overlap)}/{delay}"]={"accuracy":hits/total,"loss":loss/total,"n":total}
                if mode in ("adaptive","adaptive_aux","context","context_aux","discrete","hybrid"):
                    gate_stats[f"{n}/{int(overlap)}/{delay}"]=dict(tp=tp,fp=fp,fn=fn,tn=tn)
    x,_=batch(torch.Generator().manual_seed(42),32,2)
    err=float((m(x)[:,:16]-m(x[:,:16])).abs().max()); assert err<1e-4
row=dict(model=kind,memory=mode,seed=seed,parameters=count(m),steps=steps,seconds=time.perf_counter()-start,causal_error=err,recall=result,gate_stats=gate_stats,chance=1/16)
print(json.dumps(row),flush=True)
with open("recall-result.json","w") as f:json.dump(row,f)
