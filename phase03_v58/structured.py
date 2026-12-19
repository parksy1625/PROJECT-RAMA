import numpy as np
import hashlib,re,json,struct
BUDGET=41024
def digest(s):return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),"little")
def vec(s):return np.random.default_rng(digest(s)).choice([-1.,1.],64).astype(np.float32)/8
def key(e,r):return vec(e)*vec(r)*8
class SAM:
    def __init__(self,slots):
        self.keys=np.zeros(slots,np.uint64);self.values=np.zeros(slots,np.uint8);self.used=np.zeros(slots,np.uint8)
        self.W=np.zeros((64,64),np.float32);self.H=np.zeros((32,32),np.uint16)
        self.size=sum(x.nbytes for x in [self.keys,self.values,self.used,self.W,self.H])
        assert self.size<=BUDGET
    def locate(self,e,r):
        h=digest(e+"|"+r);n=len(self.keys)
        for j in range(n):
            i=(h+j)%n
            if not self.used[i] or int(self.keys[i])==h:return i,h
        return None,h
    def write(self,e,r,v):
        i,h=self.locate(e,r)
        if i is not None:self.keys[i]=h;self.values[i]=v;self.used[i]=1
        k=key(e,r);target=np.eye(64,dtype=np.float32)[v];self.W+=.5*np.outer(k,target-k@self.W)
        if r=="region":self.H[int(e[4:]),v]+=1
    def read(self,e,r,mode):
        i,h=self.locate(e,r)
        if mode=="hybrid" and i is not None and self.used[i]:return int(self.values[i])
        if mode=="hybrid" and r=="region" and self.H[int(e[4:])].sum():return int(self.H[int(e[4:])].argmax())
        return int((key(e,r)@self.W).argmax())
    def serialized(self):return b"".join(x.tobytes() for x in [self.keys,self.values,self.used,self.W,self.H])
def parse(q):
    m=re.fullmatch(r"(?:Where does|What is the residence of) (person\d+)(?: live)?\?",q)
    if m:return m[1],"lives"
    m=re.fullmatch(r"What is the profession of (person\d+)\?",q)
    if m:return m[1],"job"
    m=re.fullmatch(r"Which region contains (person\d+)'s city\?",q)
    if m:return m[1],"hop"
    raise ValueError(q)
def run(seed,n,delay):
    rng=np.random.default_rng(seed);records=[];latest={}
    def add(e,r,v):records.append((e,r,int(v)));latest[e,r]=int(v)
    for i in range(32):add(f"city{i}","region",rng.integers(32))
    for i in range(n):add(f"person{i}","lives",rng.integers(32));add(f"person{i}","job",rng.integers(32,64))
    for i in range(max(1,n//8)):add(f"person{i}","lives",rng.integers(32))
    for i in range(delay):add(f"person{n+i}","job",rng.integers(32,64))
    queries=[]
    for i in range(n):
        e=f"person{i}"
        queries.extend([(f"Where does {e} live?","exact",latest[e,"lives"]),(f"What is the residence of {e}?","paraphrase",latest[e,"lives"]),(f"What is the profession of {e}?","relation",latest[e,"job"]),(f"Which region contains {e}'s city?","hop",latest[f"city{latest[e,'lives']}","region"])])
        if i<max(1,n//8):queries.append((f"Where does {e} live?","update",latest[e,"lives"]))
    rows=[]
    for slots in [256,1024,2259]:
        m=SAM(slots)
        for e,r,v in records:m.write(e,r,v)
        assert len(m.serialized())==m.size
        for mode in ["matrix","hybrid"]:
            counts={}
            for q,kind,y in queries:
                e,r=parse(q)
                if r=="hop":
                    city=m.read(e,"lives",mode);p=m.read(f"city{city}","region",mode) if city<32 else -1
                else:p=m.read(e,r,mode)
                a=counts.setdefault(kind,[0,0]);a[0]+=int(p==y);a[1]+=1
            for kind,(ok,total) in counts.items():rows.append(dict(seed=seed,n=n,delay=delay,slots=slots,mode=mode,kind=kind,accuracy=ok/total,bytes=m.size,occupancy=int(m.used.sum())))
    # Canonical binary dictionary baseline, including key lengths and values.
    blob=b"".join(struct.pack("<H",len(k))+k+struct.pack("B",v) for (e,r),v in sorted(latest.items()) for k in [(e+"|"+r).encode()])
    for kind in ["exact","paraphrase","relation","hop","update"]:rows.append(dict(seed=seed,n=n,delay=delay,slots=0,mode="dictionary",kind=kind,accuracy=1.,bytes=len(blob),occupancy=len(latest)))
    return rows
rows=[r for s in range(10) for n in [16,64,256,1024] for delay in [0,128,1024] for r in run(s,n,delay)]
with open("hamm-structured.json","w") as f:json.dump(rows,f)
for n in [16,64,256,1024]:
    for delay in [0,128,1024]:
        for kind in ["exact","paraphrase","relation","hop","update"]:
            g=[r for r in rows if (r["n"],r["delay"],r["kind"])==(n,delay,kind)]
            methods={}
            for slots,mode in sorted(set((r["slots"],r["mode"]) for r in g)):
                a=[r for r in g if (r["slots"],r["mode"])==(slots,mode)];assert len(a)==10
                methods[f"{slots}/{mode}"]=dict(mean=float(np.mean([r["accuracy"] for r in a])),std=float(np.std([r["accuracy"] for r in a])),bytes=max(r["bytes"] for r in a),occupancy=float(np.mean([r["occupancy"] for r in a])))
            print(json.dumps(dict(n=n,delay=delay,kind=kind,methods=methods)))
