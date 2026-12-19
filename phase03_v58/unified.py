import numpy as np,json
BUDGET=41024
class Memory:
    def __init__(self,mode):
        self.mode=mode; n=4558 if mode=="exact" else 2200
        self.K=np.full(n,-1,np.int32);self.V=np.zeros(n,np.uint8);self.P=np.zeros(n,np.uint8);self.T=np.zeros(n,np.uint16)
        self.W=np.zeros((64,64),np.float32) if mode!="exact" else np.empty(0,np.float32)
        self.H=np.zeros((64,64),np.uint16) if mode!="exact" else np.empty(0,np.uint16)
        self.bytes=sum(a.nbytes for a in [self.K,self.V,self.P,self.T,self.W,self.H]);assert self.bytes<=BUDGET
    def write(self,k,v,p,t,z,g):
        hits=np.flatnonzero(self.K==k)
        if len(hits):i=int(hits[0])
        else:
            free=np.flatnonzero(self.K<0)
            if len(free):i=int(free[0])
            else:
                score=self.T.astype(np.int64)+self.P.astype(np.int64)*100000
                i=int(score.argmin())
                if self.P[i]>p:i=-1
        if i>=0:self.K[i]=k;self.V[i]=v;self.P[i]=p;self.T[i]=t
        if self.mode!="exact":
            target=np.zeros(64,np.float32);target[v]=1
            self.W+=.15*np.outer(z,target-z@self.W)
            self.H[g,v]+=1
    def read(self,k,z,g,mode):
        hit=np.flatnonzero(self.K==k)
        if mode in ("exact","unified","hybrid") and len(hit):return int(self.V[hit[0]])
        if self.mode=="exact":return -1
        h=self.H[g];total=int(h.sum())
        if mode=="concept":return int(h.argmax()) if total else -1
        if mode=="unified" and total>=4 and h.max()/total>=.8:return int(h.argmax())
        return int((z@self.W).argmax())
def run(seed,n,kind):
    rng=np.random.default_rng(seed);g=rng.integers(64,size=n);mapping=rng.permutation(64)
    y=rng.integers(64,size=n) if kind=="random" else mapping[g].copy()
    if kind=="mixed":
        mask=rng.random(n)<.2;y[mask]=rng.integers(64,size=mask.sum())
    z=rng.choice([-1.,1.],size=(n,64)).astype(np.float32)/8
    p=(rng.random(n)<.1).astype(np.uint8)
    order=rng.permutation(n);train=order[:int(.8*n)];held=order[int(.8*n):]
    rows=[]
    for arch in ["exact","unified"]:
        m=Memory(arch)
        for t,k in enumerate(train,1):m.write(int(k),int(y[k]),int(p[k]),t,z[k],int(g[k]))
        groups={"old":train[:len(train)//4],"new":train[-len(train)//4:],"important":train[p[train]>0],"all":train,"heldout":held}
        for mode in (["exact"] if arch=="exact" else ["unified","hybrid","matrix","concept"]):
            for group,ks in groups.items():
                pred=[m.read(int(k),z[k],int(g[k]),mode) for k in ks]
                rows.append(dict(seed=seed,n=n,kind=kind,mode=mode,group=group,accuracy=float(np.mean(np.array(pred)==y[ks])),bytes=m.bytes))
    return rows
rows=[r for s in range(10) for n in [1024,4096,10000] for kind in ["random","structured","mixed"] for r in run(s,n,kind)]
with open("hamm-unified.json","w") as f:json.dump(rows,f)
for n in [1024,4096,10000]:
    for kind in ["random","structured","mixed"]:
        for group in ["old","new","important","all","heldout"]:
            methods={}
            for mode in ["exact","unified","hybrid","matrix","concept"]:
                a=[r for r in rows if (r["n"],r["kind"],r["group"],r["mode"])==(n,kind,group,mode)]
                assert len(a)==10
                methods[mode]=dict(mean=float(np.mean([r["accuracy"] for r in a])),std=float(np.std([r["accuracy"] for r in a])),bytes=a[0]["bytes"])
            print(json.dumps(dict(n=n,kind=kind,group=group,methods=methods)))
