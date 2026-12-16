import argparse,json,time,zlib,struct
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--task',required=True);a=p.parse_args()
torch.set_num_threads(2);N=4096
rng=np.random.default_rng(a.seed)
keys=rng.choice(2**31,N,replace=False).astype('<u4');x=rng.integers(0,2,(N,16),dtype=np.uint8)
y=((x[:,0]^x[:,1])*32+x[:,2:7]@(2**np.arange(5))).astype(np.uint8)
if a.task=='random':y=rng.integers(64,size=N,dtype=np.uint8)
elif a.task=='noisy':
    mask=rng.random(N)<.1;y[mask]=rng.integers(64,size=mask.sum(),dtype=np.uint8)
perm=rng.permutation(N);train=perm[:3072];test=perm[3072:]
X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor((y[:,None]>>np.arange(6))&1,dtype=torch.float32)
def pack(v,b):return np.packbits(((v.reshape(-1,1).astype(np.int64)>>np.arange(b))&1).astype(np.uint8)).tobytes()
def unpack(blob,b,n):return (np.unpackbits(np.frombuffer(blob,dtype=np.uint8))[:n*b].reshape(n,b)@(2**np.arange(b))).astype(np.uint8)
directory=keys.tobytes()+np.packbits(x).tobytes()
raw=directory+pack(y,6)
def quant(w,b):
    s=w.detach().abs().max().clamp_min(1e-8);l=2**b-1
    q=((w/s+1)*l/2).round().clamp(0,l)
    return (q*2/l-1)*s,q,s
WIDTH=32
SCALE='fp32'
LEARN=False
MODE='tensor'
ACT='tanh'
def qweight(w,b):
    if MODE=='tensor':return quant(w,b)[0]
    s=w.detach().abs().amax(dim=1,keepdim=True).clamp_min(1e-8) if w.ndim==2 else w.detach().abs().max().clamp_min(1e-8)
    if MODE=='ternary':return (w/s).round().clamp(-1,1)*s
    return torch.where(w>=0,s,-s)
def scale_encode(s):
    v=s.detach().numpy().astype(np.float32)
    if SCALE=='fp32':return v.astype('<f4').tobytes()
    if SCALE=='fp16':return v.astype('<f2').tobytes()
    m=max(float(v.max()),1e-8);return struct.pack('<f',m)+np.rint(v/m*255).clip(1,255).astype(np.uint8).tobytes()
def scale_decode(buf,n):
    if SCALE=='fp32':return np.frombuffer(buf[:4*n],dtype='<f4').copy(),4*n
    if SCALE=='fp16':return np.frombuffer(buf[:2*n],dtype='<f2').astype(np.float32),2*n
    m=struct.unpack('<f',buf[:4])[0];return np.frombuffer(buf[4:4+n],dtype=np.uint8).astype(np.float32)*m/255,4+n
def trpack(q):
    q=np.asarray(q,dtype=np.uint8).flatten();q=np.pad(q,(0,(-len(q))%5));return (q.reshape(-1,5)@np.array([1,3,9,27,81])).astype(np.uint8).tobytes()
def trunpack(buf,n):
    v=np.frombuffer(buf,dtype=np.uint8).astype(np.int32);return ((v[:,None]//(3**np.arange(5)))%3).flatten()[:n]
class Model(nn.Module):
    def __init__(self):super().__init__();self.layers=nn.ModuleList([nn.Linear(16,WIDTH),nn.Linear(WIDTH,6)]);self.ab=nn.Parameter(torch.tensor([.549306,.549306]),requires_grad=LEARN)
    def forward(self,x,bits=None):
        for i,l in enumerate(self.layers):
            w,b=l.weight,l.bias
            if bits:
                qw=qweight(w,bits[i]);qb=quant(b,8)[0] if MODE!='tensor' else quant(b,bits[i])[0];w=w+(qw-w).detach();b=b+(qb-b).detach()
            x=F.linear(x,w,b)
            if i==0:x=(F.silu(x)+self.ab[0].tanh()*x.sin()+self.ab[1].tanh()*x.square()/(1+x.square())) if ACT=='n8' else x.tanh()
        return x
def serialize(m,bits):
    parts=[]
    for l,b in zip(m.layers,bits):
        for w in [l.weight,l.bias]:
            _,q,s=quant(w,b);parts.append(struct.pack('<f',s.item())+pack(q.detach().numpy().astype(np.uint8),b))
    return b''.join(parts)
def restore(blob,bits):
    m=Model();pos=0
    with torch.no_grad():
        for l,b in zip(m.layers,bits):
            for w in [l.weight,l.bias]:
                n=w.numel();size=(n*b+7)//8;s=struct.unpack('<f',blob[pos:pos+4])[0];q=unpack(blob[pos+4:pos+4+size],b,n)
                w.copy_(torch.tensor((q.astype(np.float32)*2/(2**b-1)-1)*s).reshape(w.shape));pos+=4+size
    assert pos==len(blob)
    return m
def predict(m,xx):
    with torch.no_grad():return ((m(torch.tensor(xx,dtype=torch.float32))>=0).numpy()@(2**np.arange(6))).astype(np.uint8)
def encode(pred):
    idx=np.flatnonzero(pred!=y);v=pack(y[idx],6)
    candidates=[b'I'+struct.pack('<I',len(idx))+idx.astype('<u2').tobytes()+v,b'B'+np.packbits(pred!=y).tobytes()+v,b'Z'+zlib.compress(np.bitwise_xor(pred,y).tobytes())]
    return min(candidates,key=len)
def decode(pred,b):
    out=pred.copy()
    if b[:1]==b'I':
        n=struct.unpack('<I',b[1:5])[0];idx=np.frombuffer(b[5:5+2*n],dtype='<u2');out[idx]=unpack(b[5+2*n:],6,n)
    elif b[:1]==b'B':
        idx=np.flatnonzero(np.unpackbits(np.frombuffer(b[1:513],dtype=np.uint8)));out[idx]=unpack(b[513:],6,len(idx))
    else:out=np.bitwise_xor(out,np.frombuffer(zlib.decompress(b[1:]),dtype=np.uint8))
    return out
rows=[]
def record(kind,bits,pred,blob,weights,residual,trainms,encms,decms,selected):
    rows.append(dict(kind=kind,task=a.task,seed=a.seed,bits=bits,accuracy=float((pred==y).mean()),heldout=float((pred[test]==y[test]).mean()),exact=1.,bytes=len(blob),model_bytes=weights,residual_bytes=residual,train_ms=trainms,encode_ms=encms,decode_ms=decms,selected=selected))
for kind in ['raw','zlib','tree']:
    t=time.perf_counter()
    if kind=='raw':blob=b'R'+raw;pred=y.copy()
    elif kind=='zlib':blob=b'Z'+zlib.compress(raw);pred=y.copy()
    else:
        from sklearn.tree import DecisionTreeClassifier
        # Six independently learned binary trees, serialize actual estimator.
        import pickle
        m=DecisionTreeClassifier(max_depth=5,random_state=a.seed).fit(x[train],((y[train,None]>>np.arange(6))&1))
        w=zlib.compress(pickle.dumps(m,protocol=5));pred=(m.predict(x)@(2**np.arange(6))).astype(np.uint8);res=encode(pred)
        blob=b'T'+struct.pack('<I',len(w))+directory+w+res
    enc=(time.perf_counter()-t)*1000;t=time.perf_counter()
    if kind=='tree':
        nw=struct.unpack('<I',blob[1:5])[0];d=blob[5:5+6*N];xx=np.unpackbits(np.frombuffer(d[4*N:],dtype=np.uint8)).reshape(N,16);mm=pickle.loads(zlib.decompress(blob[5+6*N:5+6*N+nw]));out=decode((mm.predict(xx)@(2**np.arange(6))).astype(np.uint8),blob[5+6*N+nw:])
    else:
        d=blob[1:] if kind=='raw' else zlib.decompress(blob[1:]);out=unpack(d[6*N:],6,N)
    assert np.array_equal(out,y)
    record(kind,'na',pred,blob,len(w) if kind=='tree' else 0,len(res) if kind=='tree' else 0,0,enc,(time.perf_counter()-t)*1000,kind)
for MODE,ACT,WIDTH,b,SCALE,LEARN in [('tensor','tanh',32,4,'fp32',False)]+[('ternary','n8',width,2,scale,learn) for width in [8,16,24,32,64] for scale in ['fp32','fp16','int8'] for learn in [False,True]]:
    torch.manual_seed(a.seed);g=np.random.default_rng(a.seed+100);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.01)
    t=time.perf_counter()
    for step in range(1500):
        ids=g.choice(train,128);loss=F.binary_cross_entropy_with_logits(m(X[ids],(b,b) if step>=200 else None),Y[ids]);opt.zero_grad();loss.backward();opt.step()
    trainms=(time.perf_counter()-t)*1000;t=time.perf_counter()
    # Serialize per-channel scales and packed codes, biases at 8 bits.
    parts=[]
    for l in m.layers:
        w=l.weight.detach();s=w.abs().amax(1).clamp_min(1e-8) if MODE!='tensor' else w.abs().max().clamp_min(1e-8).reshape(1)
        if MODE=='tensor':_,q,_=quant(w,b)
        elif MODE=='binary':q=(w>=0).byte()
        else:q=(w/s[:,None]).round().clamp(-1,1)+1
        parts.extend([scale_encode(s),trpack(q.numpy()) if MODE=='ternary' else pack(q.numpy(),b)])
        _,q,s=quant(l.bias.detach(),8 if MODE!='tensor' else b);parts.extend([struct.pack('<f',s.item()),pack(q.numpy(),8 if MODE!='tensor' else b)])
    w=b''.join(parts)+(m.ab.detach().numpy().astype('<f2').tobytes() if LEARN else b'')
    def restore_new(w):
        mm=Model();pos=0
        with torch.no_grad():
            for l in mm.layers:
                ns=1 if MODE=='tensor' else l.out_features
                s,used=scale_decode(w[pos:],ns);pos+=used
                n=l.weight.numel();nb=(n+4)//5 if MODE=='ternary' else (n*b+7)//8;q=(trunpack(w[pos:pos+nb],n) if MODE=='ternary' else unpack(w[pos:pos+nb],b,n)).astype(np.float32).reshape(l.weight.shape);pos+=nb
                v=(q*2/(2**b-1)-1)*s[0] if MODE=='tensor' else (q*2-1 if MODE=='binary' else q-1)*s[:,None]
                l.weight.copy_(torch.tensor(v))
                bb=b if MODE=='tensor' else 8;s=struct.unpack('<f',w[pos:pos+4])[0];pos+=4;n=l.bias.numel();nb=(n*bb+7)//8;q=unpack(w[pos:pos+nb],bb,n).astype(np.float32);pos+=nb;l.bias.copy_(torch.tensor((q*2/(2**bb-1)-1)*s))
            if LEARN:mm.ab.copy_(torch.tensor(np.frombuffer(w[pos:pos+4],dtype='<f2').astype(np.float32)));pos+=4
        assert pos==len(w)
        return mm
    pred=predict(restore_new(w),x);res=encode(pred)
    blob=b'N'+struct.pack('<BBBBBBI',0 if MODE=='tensor' else 1 if MODE=='binary' else 2,ACT=='n8',WIDTH,b,['fp32','fp16','int8'].index(SCALE),LEARN,len(w))+directory+w+res
    selected='neural'
    if len(blob)>len(raw)+1:blob=b'R'+raw;selected='raw'
    enc=(time.perf_counter()-t)*1000;t=time.perf_counter()
    if selected=='raw':d=blob[1:];out=unpack(d[6*N:],6,N)
    else:
        mode,act,width,bb,sc,learn,nw=struct.unpack('<BBBBBBI',blob[1:11]);assert (mode,act,width,bb,sc,learn)==(0 if MODE=='tensor' else 1 if MODE=='binary' else 2,ACT=='n8',WIDTH,b,['fp32','fp16','int8'].index(SCALE),LEARN)
        d=blob[11:11+6*N];xx=np.unpackbits(np.frombuffer(d[4*N:],dtype=np.uint8)).reshape(N,16);out=decode(predict(restore_new(blob[11+6*N:11+6*N+nw]),xx),blob[11+6*N+nw:])
    assert np.array_equal(out,y), 'value reconstruction mismatch'
    assert d[:6*N]==directory, 'key/feature directory mismatch'
    record(MODE,ACT+'-'+str(WIDTH)+'-'+SCALE+'-'+str(int(LEARN)),pred,blob,len(w),len(res),trainms,enc,(time.perf_counter()-t)*1000,selected)
for row in rows:print('BCM',json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True);Path('results/result.json').write_text(json.dumps(rows))
