"""Full-size fixtures used only for the disposable smoke run."""
import numpy as np
from pathlib import Path
from reader import PHYSICAL,REG

def test_rows(corpus):
    allowed=np.flatnonzero(corpus.split==1)
    longest=allowed[corpus.widths[allowed].argmax()]
    limit=PHYSICAL
    seen=set()
    batches=[]
    for k in range(4):
        batch=[]
        left=limit
        if k in (0,2):
            batch.append(longest)
            left-=int(corpus.widths[longest])+REG
        for kind in ('pdb','old','new'):
            target=left//2 if kind!='new' else left
            for j,(key,stem) in enumerate(corpus.names):
                if key!=kind or not (Path('data')/key/stem/'.ok').is_file():
                    continue
                a,b=corpus.starts[j:j+2]
                items=np.flatnonzero(corpus.split[a:b]==1)+a
                for row in items:
                    if row in seen or row==longest:
                        continue
                    cost=int(corpus.widths[row])+REG
                    if cost>target:
                        continue
                    batch.append(row)
                    seen.add(row)
                    left-=cost
                    target-=cost
                    if target<100:break
                if target<100:break
        print('probe pack',k,len(batch),limit-left,flush=True)
        assert left<1024
        batches.append(np.array(batch,dtype=np.int32))
    return batches
