import argparse, random, struct, zlib, lzma, bz2, json, time
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--kind',required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--task',required=True)
a=p.parse_args()
def pack(x): return struct.pack('<'+'H'*len(x),*x)
def unpack(x): return list(struct.unpack('<'+'H'*(len(x)//2),x))
def generate(n,noise):
    rng=random.Random(a.seed)
    table=[rng.randrange(512) for _ in range(64)]
    keys=[rng.randrange(64) for _ in range(n)]
    if a.task=='periodic':
        pattern=keys[:128]; keys=[pattern[i%128] for i in range(n)]
    vals=[rng.randrange(512) if a.task=='random' else (table[k]+(rng.randrange(1,512) if rng.random()<noise else 0))%512 for k in keys]
    return keys,vals
def prototype(keys,vals,group):
    counts=[Counter() for _ in range(64)]
    for k,v in zip(keys,vals): counts[group(k)][v]+=1
    table=[c.most_common(1)[0][0] if c else 0 for c in counts]
    return table
def encode(k,v,kind):
    raw=pack([x for pair in zip(k,v) for x in pair])
    if kind=='raw': return b'R'+raw
    if kind=='zlib': return b'Z'+zlib.compress(raw,9)
    if kind=='lzma': return b'L'+lzma.compress(raw)
    if kind=='bz2': return b'B'+bz2.compress(raw)
    if kind=='residual':
        t=prototype(k,v,lambda x:x)
        return b'D'+zlib.compress(pack(t)+bytes(k)+b''.join(struct.pack('<IH',i,x) for i,x in enumerate(v) if x!=t[k[i]]),9)
    if kind=='dictionary':
        pairs=list(zip(k,v)); freq=Counter(pairs); table=[x for x,_ in freq.most_common(255)]
        idx={x:i for i,x in enumerate(table)}
        stream=bytearray()
        for x in pairs:
            if x in idx: stream.append(idx[x])
            else: stream.append(255);stream.extend(pack(x))
        return b'C'+zlib.compress(bytes([len(table)])+pack([x for pair in table for x in pair])+stream,9)
    if kind=='predict':
        t=prototype(k,v,lambda x:x)
        return b'P'+zlib.compress(pack(t)+bytes(k)+pack([(x-t[y])%512 for y,x in zip(k,v)]),9)
    if kind=='adaptive':
        return min((encode(k,v,x) for x in ['raw','zlib','lzma','bz2','residual','dictionary','predict']),key=len)
    raise ValueError(kind)
def decode(blob,n):
    tag,b=blob[:1],blob[1:]
    if tag in [b'R',b'Z',b'L',b'B']:
        x=unpack({b'R':lambda x:x,b'Z':zlib.decompress,b'L':lzma.decompress,b'B':bz2.decompress}[tag](b))
        return x[::2],x[1::2]
    b=zlib.decompress(b)
    if tag==b'C':
        m=b[0];t=unpack(b[1:1+4*m]);pos=1+4*m;k=[];v=[]
        while pos<len(b):
            i=b[pos];pos+=1
            if i==255: x,y=unpack(b[pos:pos+4]);pos+=4
            else: x,y=t[2*i:2*i+2]
            k.append(x);v.append(y)
        return k,v
    t=unpack(b[:128]);k=list(b[128:128+n]);v=[t[x] for x in k]
    if tag==b'D':
        for i,x in struct.iter_unpack('<IH',b[128+n:]):v[i]=x
    elif tag==b'P':v=[(x+y)%512 for x,y in zip(v,unpack(b[128+n:]))]
    else:raise ValueError(tag)
    return k,v
rows=[]
for n in [8192,65536,250000]:
    for noise in [0,.01,.1,.5]:
        k,v=generate(n,noise)
        start=time.perf_counter();blob=encode(k,v,a.kind);enc=time.perf_counter()-start
        start=time.perf_counter();kk,vv=decode(blob,n);dec=time.perf_counter()-start
        assert (kk,vv)==(k,v)
        row=dict(kind=a.kind,seed=a.seed,task=a.task,n=n,noise=noise,raw_bytes=4*n,stored_bytes=len(blob)+4,ratio=4*n/(len(blob)+4),exact=1,encode_s=enc,decode_s=dec,codec=blob[:1].decode())
        rows.append(row);print('ACC',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(rows))
