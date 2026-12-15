import argparse,json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser()
p.add_argument('--kind',required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--task',required=True)
a=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(a.seed)
g=torch.Generator().manual_seed(a.seed+100)
base=torch.randint(2,(8,128),generator=g)
fine=(torch.rand(8,128,generator=g)<.15).long()
ctx=(torch.rand(8,128,generator=g)<.15).long()
def data(n,seed):
    g=torch.Generator().manual_seed(seed)
    i,j,k=torch.randint(8,(3,n),generator=g)
    x=base[i]^fine[j]^ctx[k]
    noise={'clean':0.,'noisy':.1,'random':.5}[a.task]
    x=x^(torch.rand(x.shape,generator=g)<noise).long()
    return i,j,k,x.float()
def features(i,j,k):
    z=[F.one_hot(i,8).float()]
    if a.kind in ['fine','context','selective']:z.append(F.one_hot(j,8).float())
    if a.kind in ['context','selective']:z.append(F.one_hot(k,8).float())
    return torch.cat(z,1)
i,j,k,x=data(16384,a.seed+200)
u,v,w,y=data(65536,a.seed+300)
z=features(i,j,k);t=features(u,v,w)
if a.kind=='prototype':
    probs=torch.stack([x[i==n].mean(0) for n in range(8)])[u]
    weights=8*128*4
else:
    m=nn.Sequential(nn.Linear(z.shape[1],128),nn.SiLU(),nn.Linear(128,128))
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    for step in range(1500):
        ix=torch.randint(len(x),(128,))
        loss=F.binary_cross_entropy_with_logits(m(z[ix]),x[ix])
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():probs=m(t).sigmoid()
    weights=sum(q.numel()*q.element_size() for q in m.parameters())
pred=probs>=.5
conf=torch.maximum(probs,1-probs)
rows=[]
for threshold in [.5,.8,.95,.99]:
    keep=conf>=threshold
    correct=pred==y.bool()
    row=dict(kind=a.kind,seed=a.seed,task=a.task,threshold=threshold,coverage=keep.float().mean().item(),accepted_accuracy=(correct&keep).sum().item()/max(1,keep.sum().item()),bit_accuracy=correct.float().mean().item(),record_accuracy=correct.all(1).float().mean().item(),false_confident=(~correct&keep).float().mean().item(),brier=(probs-y).square().mean().item(),weight_bytes=weights,stored_bits=3 if a.kind in ['prototype','coarse'] else 6,context_bits=3 if a.kind in ['context','selective'] else 0)
    rows.append(row);print('SRM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(rows))
