import json, numpy as np, torch
from pathlib import Path
from reader import Reader, Epoch,views
from model import InverseFold
from bench_opt import make_opts
from schedule import digest
import fast_ops
torch.set_num_threads(3)
corpus=Reader()
test=np.arange(65280)
for start in (1,5):
    a=np.stack([views(test,i) for i in range(start,start+4)])
    assert (np.sort(a,axis=0)==np.arange(4)[:,None]).all()
print('4-view PCA permutation passed',np.bincount(a[1]))
net=InverseFold().train()
fast_ops.install(net)
opts=make_opts(net)
allocated=[p for o in opts for g in o.param_groups for p in g['params']]
assert {id(p) for p in allocated}=={id(p) for p in net.parameters() if p.requires_grad}
assert len(allocated)==len({id(p) for p in allocated})
assert not net.fixed.training and not any(p.requires_grad for p in net.fixed.parameters())
assert net.seq.lm_head.weight.shape==(20,768)
assert int((net.targets>=0).sum())==20
for k,o in enumerate(opts):
    for g in o.param_groups:
        print(type(o).__name__,g['lr'],g['weight_decay'],sum(p.numel() for p in g['params']))
print('params',sum(p.numel() for p in net.parameters()),'trainable',sum(p.numel() for p in allocated))
print('read heads',len(net.gr),net.gr[-1].write)
meta=json.load(open('plans/epochs.json'))
v=json.load(open('plans/validation.json'))
rows=np.flatnonzero(corpus.split==1)
long=rows[corpus.widths[rows].argmax()]
longval=max(sum(v.values(),[]),key=lambda i:corpus.widths[i])
for i,split in [(long,1),(longval,2)]:
    raw=corpus.train_batch([i],1,0) if split==1 else corpus.read([i],2)
    assert raw['residues']==corpus.widths[i]==len(raw['tensors']['seq'])
    assert ('view' in raw['tensors'])==(split==1)
    print('longest',int(i),split,raw['residues'],raw['max_h'])
for log_line,checkpoint in zip(Path('code/ref/init.sha256').read_text().splitlines(),['sequence11.pt','structure14.pt'],strict=True):
    assert digest(Path(checkpoint))==log_line.split()[0]
assert all(x['max_physical']==131072 for x in meta['epochs'])
signs=net.signs
assert signs.shape==(4,3) and (signs.prod(1)==1).all()
assert net.targets.ge(0).sum()==20
from probe_rows import test_rows
for i,rows in enumerate(test_rows(corpus)):
    batch=corpus.train_batch(rows,1,i)
    assert batch['tokens']==(corpus.widths[rows]+8).sum()
    assert batch['original']==batch['residues']
    print('physical',i,batch['tokens'],batch['structures'],batch['max_h'])
for e,info in enumerate(meta['epochs'],1):
    spec=Epoch(e)
    assert spec.steps==info['ordinary_steps'] and len(spec.pending)==0
    assert np.array_equal(np.sort(spec.order),np.arange(2*spec.steps))
    for ext,col in [('npy','sha'),('npz','packing_sha')]:
        assert digest(Path('plans')/f'schedule{e}.{ext}')==info[col]
    print('schedule',e,spec.steps)
assert int(meta['train'])==int((corpus.split==1).sum())==25068227
assert int((corpus.split==2).sum())==8566
assert set(v)=={'old','new','pdb'}
assert all(int(corpus.split[r])==2 for group in v.values() for r in group)
assert not (corpus.split[corpus.widths>32760]>0).any()
assert digest(Path('plans/fold_index.npz'))==meta['split_sha']
assert digest(Path('plans/validation.json'))==meta['valid_sha']
print('cpu_pass')
