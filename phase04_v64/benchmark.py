import random,struct,zlib,json,heapq
from pathlib import Path
def run(seed,budget,policy):
    rng=random.Random(seed); events=[]; mem={}; used=0; evicted=0
    # Repeated concepts and unique episodes; importance is an observable input cue.
    concepts=[rng.randbytes(64) for _ in range(32)]
    for t in range(8192):
        k=rng.randrange(2048); important=rng.random()<.1
        v=concepts[k%32] if rng.random()<.75 else rng.randbytes(64)
        events.append((k,v,important,t))
    latest={}
    def pack(k,v,imp,t,count):
        raw=v; z=zlib.compress(v)
        mode=0; payload=raw
        if policy=='smm':
            if v==concepts[k%32]:mode=1;payload=b''
            elif len(z)<len(raw):mode=2;payload=z
        return struct.pack('<HIBHB',k,t,int(imp),count,mode)+payload
    def unpack(b):
        k,t,imp,count,mode=struct.unpack('<HIBHB',b[:10]);v=concepts[k%32] if mode==1 else zlib.decompress(b[10:]) if mode==2 else b[10:]
        return k,v,imp,t,count
    overhead=2048 if policy=='smm' else 0
    for k,v,imp,t in events:
        latest[k]=(v,imp,t)
        old=mem.pop(k,None)
        count=1
        if old:
            used-=len(old)+2; count=min(65535,unpack(old)[4]+1)
        b=pack(k,v,imp,t,count);mem[k]=b;used+=len(b)+2
        while used+overhead>budget:
            def score(key):
                _,_,i,ts,c=unpack(mem[key])
                if policy=='fifo':return ts
                if policy=='importance':return i*100000+ts
                return (1+8*i+min(c,8))/(1+(t-ts)/512)/(len(mem[key])+2)
            victim=min(mem,key=score);used-=len(mem.pop(victim))+2;evicted+=1
    archive=(b''.join(concepts) if policy=='smm' else b'')+b''.join(struct.pack('<H',len(b))+b for b in mem.values())
    assert len(archive)==used+overhead<=budget
    restored={};o=overhead
    while o<len(archive):
        size=struct.unpack('<H',archive[o:o+2])[0];o+=2
        k,v,*_=unpack(archive[o:o+size]);o+=size;restored[k]=v
    assert all(latest[k][0]==v for k,v in restored.items())
    high=[k for k in latest if latest[k][1]]
    return dict(seed=seed,budget=budget,policy=policy,bytes=len(archive),retained=len(restored),recall=len(restored)/len(latest),important_recall=sum(k in restored for k in high)/len(high),evicted=evicted)
rows=[run(s,b,p) for s in range(3) for b in [8192,16384,32768,65536] for p in ['fifo','importance','smm']]
for row in rows:print('SMM',json.dumps(row))
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
for b in [8192,16384,32768,65536]:
    for p in ['fifo','importance','smm']:
        q=[r for r in rows if r['budget']==b and r['policy']==p]
        print('SUMMARY',json.dumps(dict(budget=b,policy=p,**{k:sum(r[k] for r in q)/3 for k in ['bytes','retained','recall','important_recall','evicted']})))
