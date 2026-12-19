"""Reference memory module; not a trained language model."""
import numpy as np

class HAMM:
    def __init__(self, slots=32, dim=32, levels=8):
        self.keys=np.full(slots,-1,dtype=np.int64)
        self.values=np.zeros(slots,dtype=np.int64)
        self.priority=np.zeros(slots,dtype=np.float32)
        self.matrix=np.zeros((dim,dim),dtype=np.float32)
        self.centroids=np.zeros((levels,dim),dtype=np.float32)
        self.counts=np.zeros(levels,dtype=np.int64)

    @property
    def state_bytes(self):
        return sum(x.nbytes for x in vars(self).values())

    def exact_write(self,key,value,importance=1.):
        matches=np.flatnonzero(self.keys==key)
        free=np.flatnonzero(self.keys==-1)
        i=int(matches[0] if len(matches) else free[0] if len(free) else self.priority.argmin())
        if not len(matches) and not len(free) and importance<self.priority[i]:
            return False
        self.keys[i],self.values[i],self.priority[i]=key,value,importance
        return True

    def exact_read(self,key):
        idx=np.flatnonzero(self.keys==key)
        return int(self.values[idx[0]]) if len(idx) else None

    def semantic_write(self,key,value,rate=1.):
        k=np.asarray(key,dtype=np.float32)
        k=k/max(float(np.linalg.norm(k)),1e-8)
        self.matrix+=rate*np.outer(k,value-k@self.matrix)

    def semantic_read(self,key):
        k=np.asarray(key,dtype=np.float32)
        return (k/max(float(np.linalg.norm(k)),1e-8))@self.matrix

    def consolidate(self,vector,threshold=.95):
        v=np.asarray(vector,dtype=np.float32)
        v=v/max(float(np.linalg.norm(v)),1e-8)
        scores=self.centroids@v
        i=int(scores.argmax())
        if self.counts[i]==0 or scores[i]<threshold:
            i=int(self.counts.argmin())
            self.centroids[i]=v
            self.counts[i]=1
        else:
            n=int(self.counts[i])
            c=self.centroids[i]*n+v
            self.centroids[i]=c/max(float(np.linalg.norm(c)),1e-8)
            self.counts[i]+=1
        return i
