import argparse,csv,os,time,torch
from torch import nn
from neuron_benchmark import Neuron
torch.set_num_threads(2)
class LM(nn.Module):
 def __init__(self,k):
  super().__init__();self.emb=nn.Embedding(128,64);self.pos=nn.Embedding(64,64);self.att=nn.MultiheadAttention(64,4,batch_first=True);self.norm=nn.LayerNorm(64);self.ff=nn.Sequential(nn.Linear(64,128),Neuron(128,k),nn.Linear(128,64));self.out=nn.Linear(64,128)
 def forward(self,x):
  h=self.emb(x)+self.pos(torch.arange(x.size(1)));mask=torch.ones(x.size(1),x.size(1),dtype=torch.bool).triu(1);h=h+self.att(h,h,h,attn_mask=mask,need_weights=False)[0];h=h+self.ff(self.norm(h));return self.out(h)
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.manual_seed(a.seed)
 # Synthetic token grammar: independent sequences, deterministic recurrence with random initial tokens.
 x=torch.randint(0,128,(4608,65))
 for i in range(3,65):x[:,i]=(x[:,i-1]+3*x[:,i-3])%128
 tr,te=x[:4096],x[4096:]
 os.makedirs('results',exist_ok=True)
 with open(f'results/lm-{a.seed}.csv','w') as f:
  w=csv.writer(f);w.writerow(['seed','kind','params','test_loss','accuracy','seconds'])
  for k in ['gelu','silu','adaptive','polynomial','n3','n4','n5','n6','n8']:
   torch.manual_seed(a.seed+1);m=LM(k);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(a.seed+2);st=time.perf_counter()
   for _ in range(1000):
    b=tr[torch.randint(len(tr),(16,),generator=g)];opt.zero_grad();loss=nn.functional.cross_entropy(m(b[:,:-1]).reshape(-1,128),b[:,1:].reshape(-1));loss.backward();opt.step()
   m.eval();loss=acc=0
   with torch.no_grad():
    for b in te.split(16):
     y=m(b[:,:-1]);loss+=float(nn.functional.cross_entropy(y.reshape(-1,128),b[:,1:].reshape(-1)));acc+=float((y.argmax(-1)==b[:,1:]).float().mean())
   row=[a.seed,k,sum(p.numel() for p in m.parameters()),loss/32,acc/32,time.perf_counter()-st];w.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':main()
