import random,struct,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
def generate(seed):
    rng=random.Random(seed); concepts=[rng.randbytes(64) for _ in range(32)]; events=[]; queries={}
    for t in range(4096):
        k=rng.randrange(512); cue=rng.randrange(4); novelty=rng.random()<.25
        v=rng.randbytes(64) if novelty else concepts[k%32]
        events.append((k,cue,novelty,v))
        prob=[.08,.25,.55,.85][cue]*(.7 if novelty else 1)
        if rng.random()<prob:
            qt=t+rng.randint(32,1024);queries.setdefault(qt,[]).append(t)
    return concepts,events,queries
def features(events):
    counts={};last={};out=[]
    for t,(k,c,n,v) in enumerate(events):
        out.append([float(c==i) for i in range(4)]+[float(n),math.log1p(counts.get(k,0))/4,min(t-last.get(k,t),1024)/1024])
        counts[k]=counts.get(k,0)+1;last[k]=t
    return np.array(out,dtype=np.float32)
class N8(nn.Module):
    def __init__(self):
        super().__init__();self.a=nn.Parameter(torch.zeros(()));self.b=nn.Parameter(torch.zeros(()))
    def forward(self,x):return torch.nn.functional.silu(x)+self.a.tanh()*x.sin()+self.b.tanh()*x.square()/(1+x.square())
def model():return nn.Sequential(nn.Linear(7,16),N8(),nn.Linear(16,1))
def train(seed):
    torch.manual_seed(seed);xs=[];ys=[]
    for j in range(4):
        _,e,q=generate(10000+seed*10+j);y=np.zeros(len(e),np.float32)
        for ids in q.values():y[ids]=1
        xs.append(features(e));ys.append(y)
    x=torch.from_numpy(np.concatenate(xs));y=torch.from_numpy(np.concatenate(ys));m=model();opt=torch.optim.Adam(m.parameters(),lr=.01)
    for _ in range(600):
        i=torch.randint(len(x),(256,));loss=nn.functional.binary_cross_entropy_with_logits(m(x[i]).flatten(),y[i]);opt.zero_grad();loss.backward();opt.step()
    weights=b''.join(p.detach().numpy().astype('<f4').tobytes() for p in m.parameters())
    restored=model();off=0
    with torch.no_grad():
        for p in restored.parameters():
            n=p.numel();p.copy_(torch.from_numpy(np.frombuffer(weights,dtype='<f4',count=n,offset=off).copy()).reshape(p.shape));off+=4*n
    return restored,weights
def run(seed,budget,policy,m,weights):
    concepts,e,q=generate(seed);x=features(e)
    with torch.no_grad():pred=m(torch.from_numpy(x)).sigmoid().flatten().numpy()
    labels=np.zeros(len(e),np.float32)
    for ids in q.values():labels[ids]=1
    mem={};used=0;hits=total=oldhits=oldtotal=0;evicted=0;peak=0
    overhead=2048+(len(weights) if policy=='learned' else 0)
    for t in range(len(e)+1024):
        for i in q.get(t,[]):
            total+=1;oldtotal+=int(t-i>=512)
            if i in mem:
                b=mem[i];ts,k,mode=struct.unpack('<IHB',b[:7]);v=concepts[k%32] if mode==1 else b[7:]
                assert ts==i and k==e[i][0] and v==e[i][3]
                hits+=1;oldhits+=int(t-i>=512)
        if t>=len(e):continue
        k,c,n,v=e[t];mode=int(v==concepts[k%32]);b=struct.pack('<IHB',t,k,mode)+(b'' if mode else v)
        mem[t]=b;used+=len(b)+2
        def score(i):
            if policy=='fifo':return i
            if policy=='cue':return (1+e[i][1])/(1+(t-i)/512)/(len(mem[i])+2)
            if policy=='learned':return float(pred[i])/(1+(t-i)/512)/(len(mem[i])+2)
            return 1/(1+(t-i)/512)/(len(mem[i])+2)
        while used+overhead>budget:
            victim=min(mem,key=score);used-=len(mem.pop(victim))+2;evicted+=1
        peak=max(peak,used+overhead)
    archive=b''.join(concepts)+(weights if policy=='learned' else b'')+b''.join(struct.pack('<H',len(b))+b for b in mem.values())
    assert len(archive)==used+overhead<=budget
    off=overhead
    while off<len(archive):
        n=struct.unpack('<H',archive[off:off+2])[0];off+=2;b=archive[off:off+n];off+=n
        ts,k,mode=struct.unpack('<IHB',b[:7]);assert (concepts[k%32] if mode else b[7:])==e[ts][3]
    return dict(seed=seed,budget=budget,policy=policy,recall=hits/total,old_recall=oldhits/oldtotal,hits=hits,queries=total,retained=len(mem),bytes=len(archive),peak=peak,evicted=evicted,brier=float(np.mean((pred-labels)**2)),model_bytes=len(weights) if policy=='learned' else 0)
rows=[]
for s in range(3):
    m,w=train(s)
    for b in [8192,16384,32768,65536]:
        for p in ['fifo','cost','cue','learned']:
            row=run(s,b,p,m,w);rows.append(row);print('EIM',json.dumps(row),flush=True)
for b in [8192,16384,32768,65536]:
    for p in ['fifo','cost','cue','learned']:
        q=[r for r in rows if r['budget']==b and r['policy']==p]
        print('SUMMARY',json.dumps(dict(budget=b,policy=p,**{k:sum(r[k] for r in q)/3 for k in ['recall','old_recall','hits','queries','retained','bytes','peak','evicted','brier','model_bytes']})))
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
