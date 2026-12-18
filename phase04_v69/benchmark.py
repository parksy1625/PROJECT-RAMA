import random,struct,zlib,json,time,collections,argparse
from pathlib import Path
class Memory:
    def __init__(self,budget,mode):
        self.budget=budget;self.mode=mode;self.centers=[];self.records=collections.OrderedDict();self.used=8
    def put(self,k,v):
        if k in self.records:self.used-=len(self.records.pop(k))+4
        b=b'\xff'+v
        if self.mode=='rama':
            ds=[sum(a!=b for a,b in zip(v,c)) for c in self.centers]
            j=min(range(len(ds)),key=ds.__getitem__) if ds else -1
            if (j<0 or ds[j]>8) and len(self.centers)<64 and self.used+32<=self.budget:
                j=len(self.centers);self.centers.append(v);self.used+=32
            if j>=0:
                diff=[i for i in range(32) if v[i]!=self.centers[j][i]]
                alt=bytes([j])+sum(1<<i for i in diff).to_bytes(4,'little')+bytes(v[i] for i in diff)
                if len(alt)<len(b):b=alt
        self.records[k]=b;self.used+=len(b)+4
        while self.used>self.budget:
            _,a=self.records.popitem(last=False);self.used-=len(a)+4
    def get(self,k):
        b=self.records.get(k)
        if b is None:return None
        if b[0]==255:return b[1:]
        v=bytearray(self.centers[b[0]]);mask=int.from_bytes(b[1:5],'little');j=5
        for i in range(32):
            if mask>>i&1:v[i]=b[j];j+=1
        return bytes(v)
    def dump(self):
        return struct.pack('<4sHH',b'RM69',len(self.centers),len(self.records))+b''.join(self.centers)+b''.join(struct.pack('<HH',k,len(b))+b for k,b in self.records.items())
    @classmethod
    def load(cls,b,budget,mode):
        magic,n,k=struct.unpack('<4sHH',b[:8]);assert magic==b'RM69'
        m=cls(budget,mode);o=8
        for _ in range(n):m.centers.append(b[o:o+32]);o+=32
        for _ in range(k):
            key,s=struct.unpack('<HH',b[o:o+4]);o+=4;m.records[key]=b[o:o+s];o+=s
        assert o==len(b)<=budget;m.used=o;return m
def run(seed,task,budget,mode,n):
    rng=random.Random(seed);truth=[rng.randbytes(32) for _ in range(64)];m=Memory(budget,mode);latest={};hits=total=oldhits=oldtotal=0;peak=8;query_ns=0;start=time.perf_counter()
    for t in range(n):
        k=rng.randrange(4096);v=truth[k%32+(32 if task=='drift' and t>=n//2 else 0)]
        if task=='random':v=rng.randbytes(32)
        elif task=='noisy':v=bytes(rng.randrange(256) if rng.random()<.15 else a for a in v)
        q=rng.randrange(4096)
        if q in latest:
            target,ts=latest[q];old=t-ts>=1024;total+=1;oldtotal+=old
            a=time.perf_counter_ns();pred=m.get(q);query_ns+=time.perf_counter_ns()-a
            ok=pred==target;hits+=ok;oldhits+=ok and old
        latest[k]=(v,t);m.put(k,v);peak=max(peak,m.used)
        if (t+1)%16384==0:
            blob=m.dump();assert len(blob)==m.used<=budget
            restored=Memory.load(blob,budget,mode)
            for key in restored.records:assert restored.get(key)==latest[key][0]
            m=restored
    blob=m.dump();assert len(blob)==m.used<=budget
    restored=Memory.load(blob,budget,mode)
    for key in restored.records:assert restored.get(key)==latest[key][0]
    raw=b''.join(struct.pack('<H',k)+m.get(k) for k in m.records)
    return dict(seed=seed,task=task,budget=budget,mode=mode,n=n,recall=hits/max(1,total),old_recall=oldhits/max(1,oldtotal),queries=total,peak=peak,bytes=len(blob),retained=len(m.records),concepts=len(m.centers),query_us=query_ns/max(1,total)/1000,seconds=time.perf_counter()-start,same_records_zlib=len(zlib.compress(raw,9)),same_records_raw=len(raw),exact=True)
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args();rows=[]
for b in [8192,32768,65536]:
    for mode in ['raw','rama']:
        row=run(a.seed,a.task,b,mode,100000);rows.append(row);print('FINAL',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
