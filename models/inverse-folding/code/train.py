"""Inverse folding with the audited Fold172M split and per-assembly PCA augmentation."""
import os,sys,time,json,math,hashlib,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from model import InverseFold
from bench_opt import make_opts
from reader import Reader,Epoch,gpu,PLANS
from schedule import digest,write_json,pack
import fast_ops

CK=Path('checkpoints')
seed=20261229

def record(event,**details):
    row=dict(time=datetime.now(timezone.utc).isoformat(),event=event,**details)
    print(json.dumps(row,allow_nan=False),flush=True)
    with open('logs/check.jsonl' if smoke else 'logs/train.jsonl','a') as file:
        print(json.dumps(row,allow_nan=False),file=file)
    write_json(Path('logs/check.json' if smoke else 'status.json'),row)

def saved(path,obj):
    part=path.with_suffix('.writing')
    with part.open('wb') as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)

def publish(source,name):
    path=CK/name
    temp=path.with_suffix('.link')
    temp.unlink(missing_ok=True)
    os.link(source,temp)
    temp.replace(path)

def digest_code():
    h=hashlib.sha256()
    for f in [*sorted(Path('code').rglob('*.py')),PLANS/'epochs.json',PLANS/'full_lengths.npy',PLANS/'fold_index.npz',PLANS/'validation.json']:
        h.update(f.name.encode())
        h.update(digest(f).encode())
    return h.hexdigest()

class Run:
    def __init__(self):
        assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
        torch.manual_seed(seed)
        torch.set_float32_matmul_precision('high')
        self.config=json.loads((PLANS/'epochs.json').read_text())
        self.total=self.config['steps']
        assert len(self.config['epochs'])==8
        self.signature=digest_code()
        hashes=[x.split()[0] for x in Path('code/ref/init.sha256').read_text().splitlines()]
        assert [digest(Path(f)) for f in ['sequence11.pt','structure14.pt']]==hashes
        self.net=InverseFold().cuda().train()
        fast_ops.install(self.net)
        assert len(self.net.gr)==25 and self.net.gr[-1].write is None
        assert len(self.net.seq.blocks)==12 and all(b.ffn.forward.__module__=='fast_ops' for b in self.net.seq.blocks)
        assert not self.net.seq.activation_checkpointing and not self.net.fixed.activation_checkpointing
        assert not self.net.fixed.training and not any(p.requires_grad for p in self.net.fixed.parameters())
        self.trainable={k:p for k,p in self.net.named_parameters() if p.requires_grad}
        self.params=list(self.trainable.values())
        self.ema=[p.detach().clone() for p in self.params]
        self.opts=make_opts(self.net)
        allocated=[p for o in self.opts for g in o.param_groups for p in g['params']]
        assert len({id(p) for p in allocated})==len(allocated)==len(self.params)
        assert {id(p) for p in allocated}=={id(p) for p in self.params}
        report={}
        for opt in self.opts:
            for group in opt.param_groups:
                key=type(opt).__name__+('_pretrained' if group['lr']<5e-6 else '_new')
                report[key]=report.get(key,0)+sum(p.numel() for p in group['params'])
        record('optimizer_groups',**report)
        self.rng=torch.Generator(device='cuda')
        self.groups=[]
        for opt in self.opts:
            for g in opt.param_groups:
                self.groups.append((g,g['lr']*10.))
        assert {round(rate,10) for _,rate in self.groups}=={1e-5,1e-4}
        self.current=dict(epoch=1,next_index=0,updates=0,best=None,tokens=0)
        self.corpus=Reader()
        self.executor=ThreadPoolExecutor(1)
        self.valid=json.loads((PLANS/'validation.json').read_text())
        self.valbatches={}
        self.valid_rows={}
        for key,values in self.valid.items():
            rows=np.array(values,np.int32)
            assert (self.corpus.split[rows]==2).all()
            self.valid_rows[key]=rows
        self.latest=CK/'latest.pt'
        assert self.config['source_limit']==32760 and self.config['train']==25068227
        assert digest(PLANS/'fold_index.npz')==self.config['split_sha']
        assert digest(PLANS/'validation.json')==self.config['valid_sha']
        if not smoke and self.latest.exists() != ('--resume' in sys.argv):
            raise ValueError('Specify --resume exactly when a new-run checkpoint exists')
        if self.latest.exists():
            self.load()
        record('initialized',**self.current,gpu=torch.cuda.get_device_name(0),device=os.environ['CUDA_VISIBLE_DEVICES'],
               steps=self.total,activation_checkpointing=False,ffn_triton=12,gates_triton=25,
               params=sum(p.numel() for p in self.net.parameters()),trainable=sum(p.numel() for p in self.params),
               signature=self.signature,torch=torch.__version__,opts=[type(o).__name__ for o in self.opts])

    def save(self,alias=None):
        if self.latest.is_file():
            publish(self.latest,'previous.pt')
        state={'state':self.current,'signature':self.signature,'model':self.net.state_dict(),
               'ema':dict(zip(self.trainable,self.ema,strict=True)),
               'optimizers':[o.state_dict() for o in self.opts]}
        saved(self.latest,state)
        if alias:publish(self.latest,alias)

    def load(self):
        ck=torch.load(self.latest,weights_only=True,map_location='cpu',mmap=True)
        if ck['signature']!=self.signature:
            raise ValueError('Incompatible model, data or code signature')
        self.net.load_state_dict(ck['model'],strict=True)
        self.current=ck['state']
        for opt,state in zip(self.opts,ck['optimizers'],strict=True):
            opt.load_state_dict(state)
        # load_state_dict replaces group dicts. Rebind LR schedule to the live optimizers.
        rates=[rate for _,rate in self.groups]
        self.groups=[(g,rate) for g,rate in zip(
            (g for opt in self.opts for g in opt.param_groups),rates,strict=True)]
        assert [o.param_groups[j]['lr'] for o in self.opts for j in range(len(o.param_groups))]==[
            g['lr'] for g,_ in self.groups]
        with torch.no_grad():
            for k,t in zip(self.trainable,self.ema,strict=True):
                t.copy_(ck['ema'][k])
        assert sum(len(o.state) for o in self.opts)==len(self.params)

    def rates(self,k):
        factor=(.1+.9*(k-1)/4999 if k<=5000 else
                .1+.45*(1+math.cos(math.pi*(k-5000)/(self.total-5000))))
        for g,top in self.groups:
            g['lr']=top*factor
        return 1.e-5*factor,1.e-4*factor

    def update(self,pair,k):
        self.rng.manual_seed(seed+k)
        for o in self.opts:o.zero_grad(set_to_none=True)
        old,new=self.rates(k)
        weight=sum(r['residues'] for r in pair)
        stats=torch.zeros(3,device='cuda')
        for raw in pair:
            b=gpu(raw)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                values=self.net(b,generator=self.rng)
                loss=values[0]/weight
            loss.backward()
            stats+=values.detach()
            del loss,values,b
        # Normalize both microbatches jointly using all masked residues.
        torch._foreach_mul_([p.grad for p in self.params],weight/stats[1].clamp_min(1))
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        for o in self.opts:o.step()
        torch._foreach_lerp_(self.ema,[p.detach() for p in self.params],.001)
        if k<6 or k%50==0:
            assert all(p.grad is None for p in self.net.fixed.parameters())
            assert len(self.params)==sum(len(o.state) for o in self.opts)
            assert bool(torch.isfinite(torch.stack([p.detach().norm() for p in self.params])).all())
        return torch.cat([stats,norm[None]]),old,new

    @torch.no_grad()
    def validate(self):
        self.net.eval()
        original=[p.detach().clone() for p in self.params]
        torch._foreach_copy_([p.detach() for p in self.params],self.ema)
        result={}
        try:
            for key,items in self.valid_rows.items():
                rng=torch.Generator(device='cuda').manual_seed(seed+17)
                stats=torch.zeros(3,device='cuda',dtype=torch.float64)
                full=0
                standard=0
                if key not in self.valbatches:
                    bounds=pack(items,self.corpus.widths)
                    self.valbatches[key]=[items[i:j] for i,j in zip(bounds,bounds[1:])]
                for rows in self.valbatches[key]:
                    raw=self.corpus.read(rows,2)
                    assert raw['residues']==raw['original']
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        stats+=self.net(gpu(raw),generator=rng,time_value=0.)
                    full+=raw['residues']
                    standard+=int((self.net.targets.cpu()[raw['tensors']['seq']]>=0).sum())
                assert full==int(self.corpus.widths[items].sum())
                ce,n,h=stats.tolist()
                assert n==standard and math.isfinite(ce) and n>0
                result[key]=dict(rows=len(items),tokens=int(n),ce=ce/n,accuracy=h/n)
        finally:
            torch._foreach_copy_([p.detach() for p in self.params],original)
            self.net.train()
        values=[result[m] for m in ('old','new')]
        esm_acc=sum(x['accuracy']*x['tokens'] for x in values)/sum(x['tokens'] for x in values)
        return result,.9*esm_acc+.1*result['pdb']['accuracy']

    def stream(self,plan,start,stop):
        if smoke:
            from probe_rows import test_rows
            rows=test_rows(self.corpus)
            for i in range(2):
                yield [self.corpus.train_batch(rows[2*i+j],1,2*i+j) for j in (0,1)]
            return
        from collections import deque
        def pair(i):
            return [self.corpus.train_batch(plan.at(2*i+j),self.current['epoch'],2*i+j) for j in (0,1)]
        q=deque()
        for i in range(start,stop):
            q.append(self.executor.submit(pair,i))
            if len(q)>=5:yield q.popleft().result()
        while q:yield q.popleft().result()

    def train(self,smoke=False):
        for e in range(self.current['epoch'],9):
            meta=self.config['epochs'][e-1]
            assert digest(PLANS/f'schedule{e}.npy')==meta['sha']
            assert digest(PLANS/f'schedule{e}.npz')==meta['packing_sha']
            plan=Epoch(e)
            assert plan.steps==meta['ordinary_steps'] and len(plan.pending)==meta['overflow_count']==0
            self.net.train()
            start=self.current['next_index']
            end=plan.steps if not smoke else min(plan.steps,start+2)
            record('epoch_open',**self.current,steps_in_epoch=plan.steps,full_length_queue=len(plan.pending))
            rolling=torch.zeros(4,device='cuda',dtype=torch.float64)
            tokens=0
            pdb=0
            total_res=0
            count=0
            torch.cuda.reset_peak_memory_stats()
            tick=time.monotonic()
            for i,batches in enumerate(self.stream(plan,start,end),start):
                assert len(batches)==2 and all(8<b["tokens"]<=131072 for b in batches)
                k=self.current['updates']+1
                values,lr,top=self.update(batches,k)
                rolling+=values
                count+=1
                n=sum(b['tokens'] for b in batches)
                self.current.update(updates=k,next_index=i+1,tokens=self.current['tokens']+n)
                assert all(b['original']==b['residues'] for b in batches)
                tokens+=n
                pdb+=sum(b['pdb'] for b in batches)
                total_res+=sum(b['residues'] for b in batches)
                if k<=5 or k%50==0 or i+1==end or i-start in (0,1,4,9):
                    ce,m,h,grad=rolling.tolist()
                    seconds=time.monotonic()-tick
                    assert m>0 and math.isfinite(ce+grad)
                    record('train',**self.current,steps_in_epoch=plan.steps,total_updates_estimate=self.total,
                           loss=ce/m,masked_accuracy=h/m,grad_norm=grad/count,lr_pretrained=lr,lr_new=top,
                           pdb_fraction=pdb/total_res,global_tokens=tokens/count,seconds_per_step=seconds/count,
                           tokens_per_s=round(tokens/seconds),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                           reserved_gib=torch.cuda.max_memory_reserved()/2**30,ema=.999)
                    rolling.zero_()
                    count=tokens=pdb=total_res=0
                    torch.cuda.reset_peak_memory_stats()
                    tick=time.monotonic()
                if smoke: continue
                if k%5000==0 and i+1<end:
                    self.evaluate_and_save()
                    tick=time.monotonic()
                elif k in (1,10,100,501,510) or k%500==0:
                    saved_at=time.monotonic()
                    self.save()
                    tick+=time.monotonic()-saved_at
                    record('checkpoint',**self.current)

            if smoke:
                self.save()
                expected=self.params[0].detach().clone()
                with torch.no_grad():
                    self.params[0].zero_()
                self.load()
                assert torch.equal(expected,self.params[0])
                assert self.current['updates']==2
                for batch in batches:
                    self.net.eval()
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        aux=self.net(gpu(batch),generator=self.rng,time_value=0.)
                    assert int(aux[1])==int((self.net.targets.cpu()[batch['tensors']['seq']]>=0).sum()) and bool(torch.isfinite(aux).all())
                record('smoke_pass',**self.current,restored=True)
                return
            assert self.current['next_index']==plan.steps
            self.current.update(epoch=e+1,next_index=0)
            self.evaluate_and_save(f'epoch{e}.pt')
        record('complete',**self.current)

    def evaluate_and_save(self,alias=None):
        info,score=self.validate()
        improved=self.current['best'] is None or score>self.current['best']
        if improved:self.current['best']=score
        self.save(alias)
        if improved:publish(self.latest,'best.pt')
        record('validation',**self.current,ema_accuracy=score,validation=info)

if __name__=='__main__':
    torch.set_num_threads(4)
    smoke='--smoke' in sys.argv
    if smoke:
        CK=Path('smoke')/str(time.time_ns())
        CK.mkdir(parents=True,exist_ok=False)
    try:
        if not smoke and not Path('logs/ready.json').is_file():
            raise RuntimeError('Run the setup verification first.')
        runner=Run()
        runner.train(smoke)
    except BaseException as exc:
        record('failed',error=repr(exc))
        traceback.print_exc()
        raise
