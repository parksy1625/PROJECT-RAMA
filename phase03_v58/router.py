import numpy as np
import json
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def episode(seed,n,c,noise,policy=None):
    rng=np.random.default_rng(seed)
    keys=unit(rng.normal(size=(n,32))+c*5*rng.normal(size=(1,32))).astype(np.float32)
    y=rng.integers(0,32,n); importance=rng.random(n)
    W=np.zeros((24,32),np.float32); mean=np.zeros(32,np.float32)
    # 12 exact-vector slots, 7 semantic prototypes, all persistent arrays counted.
    K=np.zeros((12,32),np.float16); V=np.full(12,-1,np.int16); P=np.full(12,-1,np.float32)
    C=np.zeros((7,32),np.float16); H=np.zeros((7,32),np.uint16)
    F=[]; T=[]
    for i,k in enumerate(keys):
        z=k-mean*min(1,np.linalg.norm(mean)*1.5)
        novelty=np.linalg.norm(z); mean+=(k-mean)/(i+1)
        f=np.array([1,importance[i],novelty,np.linalg.norm(mean)],np.float32)
        # Teacher prioritizes important and low-novelty inputs; no query ID used.
        target=float(importance[i]>.7 or novelty<.25)
        F.append(f);T.append(target)
        score=float(f@policy) if policy is not None else importance[i]
        j=P.argmin()
        if score>P[j]:K[j]=k;V[j]=y[i];P[j]=score
        a=unit(z[:24]); v=np.eye(32,dtype=np.float32)[y[i]]
        W+=.5*np.clip(novelty,.1,1)*np.outer(a,v-a@W)
        sim=C.astype(np.float32)@k
        j=int(sim.argmax())
        if sim[j]<.85:
            j=int(H.sum(1).argmin());C[j]=k;H[j]=0
        C[j]=unit(C[j].astype(np.float32)*H[j].sum()+k)
        H[j,y[i]]+=1
    q=unit(keys+noise*rng.normal(size=keys.shape)).astype(np.float32)
    s=q@K.astype(np.float32).T;s[:,V<0]=-2
    idx=s.argmax(1); l1=np.eye(32)[np.maximum(V[idx],0)]* (V[idx]>=0)[:,None]
    l2=softmax(unit((q-mean*min(1,np.linalg.norm(mean)*1.5))[:,:24])@W*5)
    j=(q@C.astype(np.float32).T).argmax(1);l3=H[j]/np.maximum(H[j].sum(1,keepdims=True),1)
    probs=np.stack([l1,l2,l3],axis=1)
    sorted_s=np.sort(s,axis=1)
    feat=np.stack([np.ones(n),s.max(1),sorted_s[:,-1]-sorted_s[:,-2],l2.max(1),l3.max(1)],axis=1)
    correct=(probs.argmax(2)==y[:,None]).astype(float)
    size=sum(a.nbytes for a in [W,mean,K,V,P,C,H])+4*4+5*3*4
    assert size<=5824
    return np.array(F),np.array(T),feat,correct,probs,y,size
def fit(x,y):
    w=np.zeros((x.shape[1],)+y.shape[1:],np.float32)
    for _ in range(300):
        p=1/(1+np.exp(-np.clip(x@w,-20,20)))
        w-=.3*(x.T@(p-y)/len(x)+.001*w)
    return w
train=[episode(s,n,c,noise) for s in range(100,110) for n in [32,128,256] for c in [0,.5,.9] for noise in [0,.1,.3]]
policy=fit(np.concatenate([r[0] for r in train]),np.concatenate([r[1] for r in train]))
train=[episode(s,n,c,noise,policy) for s in range(100,110) for n in [32,128,256] for c in [0,.5,.9] for noise in [0,.1,.3]]
fusion=fit(np.concatenate([r[2] for r in train]),np.concatenate([r[3] for r in train]))
rows=[]
for s in range(10):
    for n in [16,32,64,128,256,1024]:
        for c in [0,.5,.9]:
            for noise in [0,.1,.3]:
                for name,p in [('fixed',None),('learned',policy)]:
                    _,_,f,_,pr,y,size=episode(s,n,c,noise,p)
                    methods={'L1':pr[:,0],'L2':pr[:,1],'L3':pr[:,2],'uniform':pr.mean(1),'confidence':(pr*softmax(f@fusion)[:,:,None]).sum(1)}
                    rows.append(dict(seed=s,n=n,c=c,noise=noise,policy=name,bytes=size,accuracy={k:float(np.mean(v.argmax(1)==y)) for k,v in methods.items()}))
with open('hamm-router.json','w') as f:json.dump(dict(policy=policy.tolist(),fusion=fusion.tolist(),rows=rows),f,indent=2)
for n in [16,32,64,128,256,1024]:
    for c in [0,.5,.9]:
        for noise in [0,.1,.3]:
            g=[r for r in rows if (r['n'],r['c'],r['noise'])==(n,c,noise)]
            assert len(g)==20
            print(json.dumps(dict(n=n,c=c,noise=noise,policies={p:{k:dict(mean=float(np.mean([r['accuracy'][k] for r in g if r['policy']==p])),std=float(np.std([r['accuracy'][k] for r in g if r['policy']==p]))) for k in g[0]['accuracy']} for p in ['fixed','learned']},bytes=g[0]['bytes'])))
