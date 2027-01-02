"""Use every full training row. Distinguish the single-device packing budget from record sizes."""
from pathlib import Path
import hashlib, json, time
import numpy as np

P=Path('plans')
D=Path('data')
B=131072
SEED=20261229

def write_json(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)

def digest(f):
    with f.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def pack(ids,width):
    sums=np.empty(len(ids)+1,dtype='int64')
    sums[0]=0
    np.cumsum(width[ids]+8,dtype='int64',out=sums[1:])
    bounds=[0]
    while bounds[-1]<len(ids):
        j=bounds[-1]
        end=sums.searchsorted(sums[j]+B,'right')-1
        bounds.append(max(j+1,int(end)))
    return np.array(bounds,dtype='int64')

def plan():
    source=np.load(P/'index.npz')
    fold=np.load(P/'fold_index.npz')
    assert np.array_equal(source['starts'],fold['starts'])
    split=fold['split']
    raw=source['split']
    widths=np.load(P/'full_lengths.npy',mmap_mode='r')
    assert np.array_equal(fold['widths'][split>0],widths[split>0])
    assert (split[widths>32760]==0).all()
    assert (raw[split>0]==split[split>0]).all()
    assert ((raw==1)&(widths>32760)).sum()==1739
    assert ((raw==2)&(widths>32760)).sum()==5
    assert np.array_equal(raw==1,(split==1)|((raw==1)&(widths>32760)))
    valid=json.loads((P/'fold_validation.json').read_text())
    assert {k:len(v) for k,v in valid.items()}=={'old':85,'new':1024,'pdb':289}
    rows=np.concatenate(list(valid.values()))
    assert len(np.unique(rows))==1398 and (split[rows]==2).all()
    write_json(P/'validation.json',valid)
    q=int(source['starts'][3446])
    esm=np.flatnonzero(split[:q]==1).astype(np.int32)
    pdb=np.flatnonzero(split[q:]==1).astype(np.int32)+q
    esm_tokens=int(widths[esm].sum())
    assert (len(esm),len(pdb))==(24830022,238205)
    summary=dict(epochs=[],steps=0,train=len(esm)+len(pdb),validation=len(rows),
                 training_max=int(widths[split==1].max()),validation_max=int(widths[rows].max()),
                 source_limit=32760,excluded_train=1739,excluded_length_val=5,held=int((split==2).sum()),
                 budget=B,accum=2,evaluation='full',inference='full',
                 split_sha=digest(P/'fold_index.npz'),valid_sha=digest(P/'validation.json'))
    print(summary,flush=True)
    for e in range(1,9):
        rng=np.random.default_rng(SEED+e)
        ids=rng.permutation(esm)
        target=round(esm_tokens/9)
        selected=[]
        while target>0:
            batch=rng.permutation(pdb)
            cs=np.cumsum(widths[batch],dtype='int64')
            if target>=cs[-1]:
                selected.append(batch)
                target-=int(cs[-1])
                continue
            k=int(cs.searchsorted(target))
            if cs[k]-target<target-(cs[k-1] if k else 0):
                k+=1
            selected.append(batch[:k])
            break
        full=np.concatenate(selected)
        regular=full
        costs=widths[regular].astype('int64')
        esm_cs=widths[ids].cumsum()
        slots=np.searchsorted(esm_cs,(costs.cumsum()-costs*.5)*esm_tokens/costs.sum(),'right')+np.arange(len(costs))
        mask=np.ones(len(regular)+len(ids),bool)
        mask[slots]=False
        mixed=np.empty(len(mask),dtype=np.int32)
        mixed[mask]=ids
        mixed[slots]=regular
        rows=mixed
        assert len(rows)==len(ids)+len(full) and (split[rows]==1).all()
        assert (np.bincount(rows[rows>=q]-q,minlength=len(split)-q)[pdb-q]>0).all()
        assert (np.bincount(rows[rows<q],minlength=q)[esm]==1).all()
        bounds=pack(mixed,widths)
        n=len(bounds)-1
        if n%2:
            k=int(np.argmax(np.diff(bounds)))
            bounds=np.insert(bounds,k+1,(bounds[k]+bounds[k+1])//2)
        used=np.add.reduceat(widths[mixed]+8,bounds[:-1])
        assert used.min()>8 and used.max()<=B and bounds[-1]==len(mixed)
        seq=rng.permutation(len(used)).astype(np.int32) if e>1 else np.arange(len(used),dtype='i4')
        if e==1:
            for i in range(0,len(seq),160):
                rng.shuffle(seq[i:i+160])
        total=int(widths[full].sum())
        size=len(used)//2
        file=P/f'schedule{e}.npy'
        np.save(file,rows)
        np.savez(file.with_suffix('.npz'),bounds=bounds,order=seq)
        summary['epochs'].append(dict(epoch=e,ordinary_steps=size,overflow_count=0,
              esm=len(ids),pdb=len(full),pdb_residues=total,pdb_fraction=total/(total+esm_tokens),
              mean_physical=float(used.mean()),max_physical=int(used.max()),
              sha=digest(file),packing_sha=digest(file.with_suffix('.npz'))))
        summary['steps']+=size
        print(summary['epochs'][-1],flush=True)
    write_json(P/'epochs.json',summary)

if __name__=='__main__':
    plan()
