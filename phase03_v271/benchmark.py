import argparse,random,json,heapq,struct
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--kind',required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--task',required=True)
a=p.parse_args()
rng=random.Random(a.seed)
N=30000
table=[rng.getrandbits(128) for _ in range(64)]
events=[(rng.randrange(64),rng.getrandbits(128),rng.random()) for _ in range(N)]
queries=random.Random(a.seed+999)
rows=[]
for budget in [4096,16384,65536]:
    mem={};heap=[];used=0
    detail=[];concept=[];du=0;cu=0
    hits=[0]*3;tot=[0]*3;weighted=0.;den=0.
    def score(i,tier):
        c,x,s=events[i]
        return (i if a.kind=='fifo' else s if a.kind=='priority' else s+.00001*i if a.kind=='hybrid' else s+.00001*i)* (1 if tier==2 else .6)
    def size(tier):return [0,5,21][tier]
    for i,(c,x,s) in enumerate(events):
        tier=2
        if a.kind=='adaptive' and s<.4:tier=1
        if a.kind.startswith('split'):tier=2
        mem[i]=(tier,c,x if tier==2 else None)
        used+=size(tier);heapq.heappush(heap,(score(i,tier),i,tier))
        if a.kind.startswith('split'):
            du+=21;heapq.heappush(detail,(s+.00001*i,i))
            fraction={'split25':.25,'split50':.5,'split75':.75,'splitdynamic':.75 if a.task=='recent' else .5}[a.kind]
            while du>int(budget*fraction):
                rank,j=heapq.heappop(detail);_,cc,_=mem[j];mem[j]=(1,cc,None);du-=21;cu+=5;used-=16;heapq.heappush(concept,(rank,j))
            while cu>budget-int(budget*fraction):
                _,j=heapq.heappop(concept);del mem[j];cu-=5;used-=5
            heap.clear()
        while used>budget:
            _,j,k=heapq.heappop(heap)
            if j not in mem or mem[j][0]!=k:continue
            used-=size(k)
            if a.kind in ['hybrid','adaptive'] and k==2:
                _,cc,_=mem[j];mem[j]=(1,cc,None);used+=size(1)
                heapq.heappush(heap,(score(j,1),j,1))
            else:del mem[j]
        assert used<=budget
        if i%10==0:
            for _ in range(4):
                j=queries.randrange(i+1) if a.task=='uniform' else max(0,i-int(queries.expovariate(1/1000))) if a.task=='recent' else queries.randrange(i+1)
                cc,xx,ss=events[j]
                if a.task=='important' and ss<.7:continue
                k=0 if ss<.33 else 1 if ss<.67 else 2
                tot[k]+=1;v=mem.get(j);ok=v is not None and v[1]==cc
                exact=ok and v[0]==2 and v[2]==xx
                hits[k]+=int(exact)
                weighted+=ss*(int(ok)+int(exact))/2;den+=ss
    row=dict(kind=a.kind,seed=a.seed,task=a.task,budget=budget,used=used,exact_by_importance=[h/max(1,t) for h,t in zip(hits,tot)],queries=tot,weighted_utility=weighted/max(den,1e-9),retained=len(mem))
    blob=b''.join(struct.pack('<IB',j,v[1]|(128 if v[0]==2 else 0))+(v[2].to_bytes(16,'little') if v[0]==2 else b'') for j,v in mem.items())
    assert len(blob)==used<=budget
    row.update(serialized_bytes=len(blob),detail_count=sum(v[0]==2 for v in mem.values()),concept_count=sum(v[0]==1 for v in mem.values()))
    rows.append(row);print('DFM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(rows))
