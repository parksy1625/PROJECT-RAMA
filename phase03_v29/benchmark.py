import argparse,json,time,zlib,struct
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser()
p.add_argument('--seed',type=int,required=True)
p.add_argument('--task',required=True)
a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed)
g=torch.Generator().manual_seed(a.seed+100)
base=torch.randint(2,(8,128),generator=g)
fine=(torch.rand(8,128,generator=g)<.15).long()
ctx=(torch.rand(8,128,generator=g)<.15).long()
def data(n,seed):
    g=torch.Generator().manual_seed(seed)
    ids=torch.randint(8,(n,3),generator=g)
    x=base[ids[:,0]]^fine[ids[:,1]]^ctx[ids[:,2]]
    x=x^(torch.rand(x.shape,generator=g)<{'clean':0,'noisy':.1,'random':.5}[a.task]).long()
    return x.float(),torch.rand(n,generator=g)
def pack(x):
    return bytes((x.long().reshape(-1,8)*torch.tensor([128,64,32,16,8,4,2,1])).sum(1).tolist())
def unpack(b):
    return ((torch.tensor(list(b))[:,None]>>torch.arange(7,-1,-1))&1).reshape(-1,128).bool()
x,_=data(16384,a.seed+200)
y,importance=data(32768,a.seed+300)
class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,24))
        self.dec=nn.Sequential(nn.Linear(24,128),nn.SiLU(),nn.Linear(128,128))
    def forward(self,x):
        logits=self.enc(x).reshape(-1,3,8)
        s=logits.softmax(-1);h=F.one_hot(s.argmax(-1),8).float()
        return self.dec((s+(h-s).detach()).flatten(1)),h
m=AE();opt=torch.optim.AdamW(m.parameters(),lr=.002)
for step in range(2000):
    ix=torch.randint(len(x),(128,))
    out,h=m(x[ix]);loss=F.binary_cross_entropy_with_logits(out,x[ix])
    opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
    out,h=m(y);ids=h.argmax(-1);codes=(ids[:,0]*64+ids[:,1]*8+ids[:,2]).tolist()
    payload=struct.pack('<'+'H'*len(codes),*codes)
    c=torch.tensor(struct.unpack('<'+'H'*len(codes),payload))
    decoded=F.one_hot(torch.stack([c//64,c//8%8,c%8],1),8).float().flatten(1)
    pred=m.dec(decoded)>0
import io
buf=io.BytesIO();torch.save(m.state_dict(),buf);weights=buf.getvalue()
raw=pack(y);residual=pack(pred^y.bool())
rows=[]
for kind in ['raw','zlib','concept','residual','select25','select50']:
    start=time.perf_counter()
    if kind=='raw':blob=raw;rest=unpack(blob);wb=0
    elif kind=='zlib':blob=zlib.compress(raw,9);rest=unpack(zlib.decompress(blob));wb=0
    else:
        wb=len(weights);rest=pred.clone();extra=b''
        if kind=='residual':
            extra=zlib.compress(residual,9);rest=pred^unpack(zlib.decompress(extra))
        elif kind.startswith('select'):
            frac=int(kind[6:])/100
            ix=importance.topk(int(len(y)*frac)).indices.sort().values
            extra=zlib.compress(struct.pack('<'+'I'*len(ix),*ix.tolist())+pack(y[ix]),9)
            d=zlib.decompress(extra);n=len(ix);j=torch.tensor(struct.unpack('<'+'I'*n,d[:4*n]));rest[j]=unpack(d[4*n:])
        blob=struct.pack('<II',len(payload),len(extra))+payload+extra
    if kind in ['raw','zlib','residual']:assert torch.equal(rest,y.bool())
    correct=rest==y.bool()
    row=dict(kind=kind,task=a.task,seed=a.seed,bit_accuracy=correct.float().mean().item(),record_accuracy=correct.all(1).float().mean().item(),weighted_accuracy=(correct.float().mean(1)*importance).sum().item()/importance.sum().item(),payload_bytes=len(blob),weight_bytes=wb,total_ratio=len(raw)/(len(blob)+wb),codec_ms=(time.perf_counter()-start)*1000)
    rows.append(row);print('UME',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(rows))
