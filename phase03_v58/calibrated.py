import numpy as np
import json
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def episode(seed,n,c,noise,policy=None,structured=False):
    rng=np.random.default_rng(seed)
    keys=unit(rng.normal(size=(n,32))+c*5*rng.normal(size=(1,32))).astype(np.float32)
    y=rng.integers(0,32,n); importance=rng.random(n)
    if structured:
        centers=unit(rng.normal(size=(8,32)))
        y=y%8
        keys=unit(centers[y]+.15*keys).astype(np.float32)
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

def features(f,pr):
    top=np.sort(pr,axis=2)
    return np.column_stack([f,top[:,1:,-1]-top[:,1:,-2],(pr[:,0].argmax(1)==pr[:,1].argmax(1)),(pr[:,2].argmax(1)==pr[:,1].argmax(1))]).astype(np.float32)
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-20,20)))
def get(seed,n,c,noise,structured):
    _,_,f,correct,pr,y,size=episode(seed,n,c,noise,structured=structured)
    return features(f,pr),correct,pr,y
def dataset(seeds):
    return [get(s,n,c,noise,b) for s in seeds for n in [32,128,256] for c in [0,.5,.9] for noise in [0,.1,.3] for b in [False,True]]
train=dataset(range(100,110))
x=np.concatenate([r[0] for r in train]); y=np.concatenate([r[1] for r in train])
w=fit(x,y)
old=fit(x[:,:5],y)
def predict(r,margin):
    f,correct,pr,y=r
    conf=sigmoid(f@w)
    idx=conf.argmax(1)
    idx=np.where(conf[np.arange(len(idx)),idx]>conf[:,1]+margin,idx,1)
    chosen=pr[np.arange(len(idx)),idx]
    # Mix calibrated candidate votes rather than incompatible raw probabilities.
    votes=np.eye(32)[pr.argmax(2)]
    mixed=(votes*conf[:,:,None]).sum(1)
    return dict(L1=correct[:,0].mean(),L2=correct[:,1].mean(),L3=correct[:,2].mean(),old_fusion=((pr*softmax(f[:,:5]@old)[:,:,None]).sum(1).argmax(1)==y).mean(),gated=(chosen.argmax(1)==y).mean(),calibrated_vote=(mixed.argmax(1)==y).mean(),oracle=correct.max(1).mean())
val=dataset(range(200,205))
margin=max([0,.05,.1,.2,.4,1.],key=lambda m:np.mean([predict(r,m)['gated'] for r in val]))
size=5012-76+w.nbytes+old.nbytes+4
assert size<=5824
rows=[]
for b in [False,True]:
    for n in [16,32,64,128,256,1024]:
        for c in [0,.5,.9]:
            for noise in [0,.1,.3]:
                group=[]
                for s in range(10):
                    r=get(s,n,c,noise,b)
                    a={k:float(v) for k,v in predict(r,margin).items()}
                    group.append(a);rows.append(dict(seed=s,n=n,c=c,noise=noise,structured=b,accuracy=a))
                print(json.dumps(dict(n=n,c=c,noise=noise,structured=b,bytes=size,margin=margin,methods={k:dict(mean=float(np.mean([a[k] for a in group])),std=float(np.std([a[k] for a in group]))) for k in group[0]})))
assert len(rows)==1080
with open('hamm-calibrated.json','w') as f:json.dump(dict(weights=w.tolist(),margin=margin,bytes=size,rows=rows),f,indent=2)
