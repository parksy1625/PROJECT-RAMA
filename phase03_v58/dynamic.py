import numpy as np
import json,hashlib
BUDGET=41024
def vector(k):
    return np.random.default_rng(k).choice([-1.,1.],64).astype(np.float32)/8
class Memory:
    def __init__(self,policy):
        self.policy=policy;self.K=np.full(1284,-1,np.int64);self.V=np.zeros(1284,np.uint8)
        self.age=np.zeros(1284,np.uint32);self.freq=np.zeros(1284,np.uint16);self.imp=np.zeros(1284,np.uint8)
        self.W=np.zeros((64,64),np.float32);self.H=np.zeros((32,64),np.uint16)
        self.t=0;self.index={}
        self.bytes=sum(a.nbytes for a in [self.K,self.V,self.age,self.freq,self.imp,self.W,self.H])
        assert self.bytes<=BUDGET, (self.bytes,BUDGET)
    def write(self,k,v,important):
        self.t+=1
        z=vector(k);target=np.eye(64,dtype=np.float32)[v]
        self.W+=.5*np.outer(z,target-z@self.W)
        self.H[k%32,v]=min(65535,int(self.H[k%32,v])+1)
        hit=k in self.index
        if hit:i=self.index[k]
        elif len(self.index)<len(self.K):i=len(self.index)
        else:
            if self.policy=="fifo" or self.policy=="lru":score=self.age.astype(float)
            elif self.policy=="importance":score=self.imp.astype(float)*1e6+self.age
            else:score=self.imp.astype(float)*1e6+np.log1p(self.freq)*128+self.age
            i=int(score.argmin())
            if self.policy in ["importance","adaptive"] and self.imp[i]>important:return
            del self.index[int(self.K[i])];self.freq[i]=0
        self.K[i]=k;self.V[i]=v;self.imp[i]=max(int(self.imp[i]),important) if hit else important
        self.freq[i]=min(65535,int(self.freq[i])+1)
        if not hit or self.policy!="fifo":self.age[i]=self.t
        self.index[k]=i
    def read(self,k,mode,touch=False):
        if mode=="hybrid" and k in self.index:
            i=self.index[k]
            if touch:
                self.freq[i]=min(65535,int(self.freq[i])+1)
                if self.policy!="fifo":self.age[i]=self.t
            return int(self.V[i])
        if mode=="concept":return int(self.H[k%32].argmax())
        return int((vector(k)@self.W).argmax())
def run(seed,n,structured,policy):
    rng=np.random.default_rng(seed);m=Memory(policy);truth={};important=set()
    def put(k):
        v=int(k%32 if structured else rng.integers(64));p=int(k%10==0)
        truth[k]=v
        if p:important.add(k)
        m.write(k,v,p)
    for k in range(n):
        put(k)
        if k%8==0:
            for j in range(4):put(k)
        if k%16==0:
            for j in range(3):m.read(max(0,k-8),"hybrid",True)
    groups={"old":range(n//4),"new":range(3*n//4,n),"important":sorted(important),"all":range(n)}
    rows=[]
    for group,ks in groups.items():
        for mode in ["hybrid","matrix","concept"]:
            a=[m.read(k,mode)==truth[k] for k in ks]
            rows.append(dict(seed=seed,n=n,structured=structured,policy=policy,group=group,mode=mode,accuracy=float(np.mean(a)),bytes=m.bytes,occupancy=len(m.index)))
    return rows
rows=[r for s in range(10) for n in [1024,4096,10000] for b in [False,True] for p in ["fifo","lru","importance","adaptive"] for r in run(s,n,b,p)]
with open("hamm-dynamic.json","w") as f:json.dump(rows,f)
for n in [1024,4096,10000]:
    for b in [False,True]:
        for group in ["old","new","important","all"]:
            g=[r for r in rows if (r["n"],r["structured"],r["group"])==(n,b,group)]
            methods={}
            for p,mode in sorted(set((r["policy"],r["mode"]) for r in g)):
                a=[r for r in g if (r["policy"],r["mode"])==(p,mode)]
                assert len(a)==10
                methods[p+"/"+mode]=dict(mean=float(np.mean([r["accuracy"] for r in a])),std=float(np.std([r["accuracy"] for r in a])),bytes=a[0]["bytes"])
            print(json.dumps(dict(n=n,structured=b,group=group,methods=methods)))
