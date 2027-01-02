from collections import OrderedDict
from pathlib import Path
import json, time
from itertools import permutations
import numpy as np
import torch

ROOT=Path('data')
PLANS=Path('plans')
REG=8
PHYSICAL=131072
LOCAL = ROOT / 'old'

def cum(a):
    out=np.empty(len(a)+1,np.int32)
    out[0]=0
    np.cumsum(a,dtype='int32',out=out[1:])
    return out

def views(rows,epoch):
    """One reproducible permutation per complex and four-epoch cycle."""
    cycle,offset=divmod(epoch-1,4)
    keys=np.asarray(rows,dtype=np.uint64)+np.uint64(20261231+cycle*100000000)
    keys=(keys^(keys>>16))*np.uint64(0x7feb352d)
    keys=(keys^(keys>>15))*np.uint64(0x846ca68b)
    perm=PERMS[(keys^(keys>>16))%24]
    return perm[:,offset].copy()


PERMS=np.asarray(list(permutations(range(4))),dtype=np.int64)


class Reader:
    def __init__(self):
        self.files=OrderedDict()
        self.names=[(k,Path(d).name) for k,d,_ in json.loads((PLANS/'index.json').read_bytes())['paths']]
        ix=np.load(PLANS/'index.npz')
        self.starts=ix['starts']
        self.widths=np.load(PLANS/'full_lengths.npy',mmap_mode='r')
        self.source_split=ix['split']
        self.split=np.load(PLANS/'fold_index.npz')['split']

    def get(self,i):
        if i in self.files:
            self.files.move_to_end(i)
            return self.files[i]
        key,stem=self.names[i]
        d=ROOT/key/stem
        coords=LOCAL/stem if key=='old' else d
        start=time.monotonic()
        while not (d/'.ok').is_file():
            if time.monotonic()-start>15:
                raise TimeoutError(str(d))
            time.sleep(3)
        def get(folder,n):
            return np.load(folder/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        off=get(coords,'offsets')
        seq=get(d,'seq')
        xyz=get(coords,'coords')
        mask=get(coords,'atom_mask')
        if key=='pdb':
            chains=get(d,'chain')
            use=1+get(d,'val').astype('u1')
        else:
            chains=None
            use=get(d,'use')
        a,b=self.starts[i:i+2]
        assert np.array_equal(use,self.source_split[a:b]) and np.array_equal(np.diff(off),self.widths[a:b]),d
        assert xyz.shape==(len(seq),3,3) and mask.shape==(len(seq),3) and int(off[-1])==len(seq)
        self.files[i]=(off,seq,xyz,mask,chains)
        if len(self.files)>128:
            self.files.popitem(last=False)
        return self.files[i]

    def read(self,rows,split=None):
        # Full-length validation and inference, even for a training ID.
        return self._materialize(np.asarray(rows,dtype=np.int64),split)

    def train_batch(self,rows,epoch,physical):
        assert 1<=epoch<=8 and physical>=0
        return self._materialize(np.asarray(rows,dtype=np.int64),1,(epoch,physical))

    def _materialize(self,rows,split,training=None):
        assert rows.ndim==1 and len(rows)>0 and rows.min()>=0 and rows.max()<len(self.widths)
        if split is not None:assert (self.split[rows]==split).all()
        sizes=self.widths[rows].astype(np.int32)
        if split is not None:
            assert sizes.max()<=32760
        n=len(rows)
        length=int(sizes.sum())
        budget=length+REG*n
        assert len(rows)>0 and sizes.min()>0
        xyz=np.empty((length,3,3),dtype='f4')
        seq=np.empty(length,'u1')
        mask=np.empty((length,3),bool)
        cuts=[]
        pos=np.empty(length,dtype='i4')
        other=np.empty_like(pos)
        pdb=0
        offset=0
        sources=self.starts.searchsorted(rows,side='right')-1
        for shard,j,width in zip(sources.tolist(),(rows-self.starts[sources]).tolist(),sizes.tolist()):
            off,q,x,m,chain=self.get(shard)
            a,b=int(off[j]),int(off[j+1])
            end=offset+width
            assert width==b-a
            seq[offset:end]=q[a:b]
            xyz[offset:end]=x[a:b]
            mask[offset:end]=m[a:b]
            if chain is None:
                pos[offset:end]=np.arange(width,dtype=np.int32)
                other[offset:end]=pos[offset:end]
            else:
                c=chain[a:b]
                start=np.r_[np.int32(0),np.flatnonzero(c[1:]!=c[:-1])+1]
                lens=np.diff(np.r_[start,width])
                p=np.arange(width,dtype=np.int32)-np.repeat(start,lens)
                pos[offset:end]=p
                other[offset:end]=p+np.repeat(np.arange(len(lens),dtype=np.int32),lens)*512
                pdb+=width
            offset=end
            cuts.append(offset)
        cu=cum(sizes)
        cu_h=cum(sizes+REG)
        assert cuts==cu[1:].tolist() and offset==length and cu_h[-1]==budget
        assert np.isfinite(xyz).all() and seq.max()<26 and np.logical_or.reduceat(mask.any(1),cu[:-1]).all()
        labels=np.repeat(np.arange(n,dtype=np.int32),sizes+REG)
        reg=(cu_h[1:,None]+np.arange(-REG,0,dtype=np.int32)[None,:]).ravel()
        ix=np.arange(length,dtype=np.int32)+np.repeat(np.arange(n,dtype=np.int32)*REG,sizes)
        ax0=np.arange(budget,dtype=np.int32)-cu_h[labels]
        ax1=ax0.copy()
        ax0[ix]=pos
        ax1[ix]=other
        fields=dict(cu=cu,cu_h=cu_h,ax0=ax0,ax1=ax1,coords=xyz,mask=mask,seq=seq.astype(np.int64),
                    ix=ix.astype(np.int64),reg=reg.astype(np.int64),labels=labels.astype(np.int64))
        if training is not None:
            fields['view']=views(rows,training[0])
        raw=dict(tensors={k:torch.from_numpy(v) for k,v in fields.items()},max_h=int(sizes.max())+REG,
                    structures=n,residues=length,tokens=budget,pdb=pdb,
                    original=length)
        return raw

def gpu(raw):
    return dict(max_h=raw['max_h'],**{k:v.cuda(non_blocking=True) for k,v in raw['tensors'].items()})

class Epoch:
    def __init__(self,e):
        p=PLANS/f'schedule{e}.npy'
        self.rows=np.load(p,mmap_mode='r')
        spec=np.load(p.with_suffix('.npz'))
        self.bounds,self.order=spec['bounds'],spec['order']
        self.steps=len(self.order)//2
        assert len(self.order)==self.steps*2
        self.pending=self.rows[self.bounds[-1]:]
    def at(self,j):
        i=self.order[j]
        return self.rows[self.bounds[i]:self.bounds[i+1]]
