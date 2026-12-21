"""Epochs 13 and 14. Continue the frozen epoch-12 recipe on the expanded index."""
import bisect
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import train_chemfacet_structure as T
from epoch14_lr import Config, Policy, check_signature
from combined_index import load_index, fixed_validation

WEIGHTS = dict(esmfold2=.45, new=.45, pdb=.10)
OLD_MANIFEST = 'dcc9cb2aea1cc582c143ff68f74db68453e465e1c8b6ffda4bd4200a9b7b4f6a'
BASELINE = dict(esmfold2=(503334,.84567888), new=(497718,.98313489), pdb=(2074295,4.32890409))

class FixedReader:
    """Materialize held-out batches once, independently of threaded training reads."""
    def __init__(self, index):
        self.reader = T.StructureBatchReader(index)
        self.cache = {}

    def read_batch(self, ids, seed, mask_min, mask_max):
        assert mask_min == mask_max == .6
        key = (ids.tobytes(), seed)
        if key not in self.cache:
            self.cache[key] = self.reader.read_batch(ids, seed, mask_min, mask_max)
        return self.cache[key]


def train_step(model, optimizer, batch, seed, lr, device, world):
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    loss, count = T.loss_and_count(model, batch, seed, device)
    total_count = count.detach().clone()
    dist.all_reduce(total_count)
    (loss * (world / (3 * total_count.clamp_min(1)))).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    bad = (~torch.isfinite(loss.detach()) | ~torch.isfinite(norm) | (total_count <= 0)).int()
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item():
        optimizer.zero_grad(set_to_none=True)
        return None
    optimizer.step()
    return loss.detach(), count.detach()


def pin_best(latest, best):
    # All writes to latest use atomic replacement, so this hard link is immutable.
    temp = best.with_suffix('.tmp.link')
    temp.unlink(missing_ok=True)
    os.link(latest, temp)
    temp.replace(best)
    temp.unlink(missing_ok=True)


def check_optimizer(optimizer, expected):
    states = optimizer.state.values()
    steps = torch.stack([item['step'] for item in states])
    if len(states) != 150 or not (steps == expected).all().item():
        raise ValueError(f'Inconsistent AdamW counters. Expected {expected}')
    for group in optimizer.param_groups:
        for p in group['params']:
            s = optimizer.state[p]
            if any(s[k].shape != p.shape for k in ('exp_avg','exp_avg_sq')):
                raise ValueError('Shape mismatch in restored AdamW state')


def run(args, rank, device, stopped):
    index = load_index()
    plans = []
    lengths = []
    for epoch in (12,13):
        meta = json.loads((T.plan_path(args,epoch)/'metadata.json').read_text())
        ids, offsets = T.load_plan(args,epoch)
        if (meta['dataset_manifest_sha256'] != index.manifest_sha256
                or meta['world_size'] != args.world_size or meta['seed'] != args.seed
                or meta['token_budget'] != args.token_budget or meta['epoch'] != epoch
                or meta['pdb_fraction'] != args.pdb_fraction
                or abs(meta['pdb_coordinate_token_fraction'] - .10) > 1e-5
                or meta['steps']*args.world_size != len(offsets)-1):
            raise ValueError('Rebuild plans for this dataset and recipe')
        plans.append((ids, offsets))
        lengths.append(meta['steps'])
    if lengths != [104435,104420]:
        raise ValueError(f'Unexpected train split: {lengths}')
    cfg = Config(sum(lengths),args.warmup_updates,args.start_lr,args.peak_lr,args.min_lr)
    if cfg != Config(208855) or (args.epoch_offset,args.epochs,args.save_every,args.world_size,
        args.token_budget,args.seed,args.activation_checkpointing) != (12,2,1000,4,32768,20261208,False):
        raise ValueError('Unexpected continuation parameters')
    if cfg.restart_at != lengths[0] or cfg.restart_warmup >= lengths[1]:
        raise ValueError('Epoch-14 schedule does not match the packed plan')
    edges = [0,lengths[0],cfg.total]
    def cursor(count):
        e = bisect.bisect_right(edges,count)-1
        return e,count-edges[e]

    reader = T.StructureBatchReader(index)
    fixed = FixedReader(index)
    validation = fixed_validation(index,args.seed,args.token_budget)
    assert set(validation) == set(WEIGHTS)
    assert all(sum(map(len,blocks)) == 1024 for blocks in validation.values())
    module = T.MolecularStructureModel(max_context=T.MAX_CONTEXT,activation_checkpointing=False).to(device)
    model = DDP(module, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
    groups = [{'params':[p for p in module.parameters() if p.ndim >= 2],'weight_decay':.05},
              {'params':[p for p in module.parameters() if p.ndim < 2],'weight_decay':0.}]
    optimizer = torch.optim.AdamW(groups, lr=cfg.peak, betas=(.9,.95), eps=1e-8, fused=True)
    old_recipe = T.declaration(args)
    if old_recipe['dataset_manifest_sha256'] != OLD_MANIFEST:
        raise ValueError('Expected the epoch-12 base manifest')
    signature = dict(old_recipe, dataset_manifest_sha256=index.manifest_sha256,
                     base_manifest_sha256=OLD_MANIFEST, validation_weights=WEIGHTS,
                     validation_mask=.60, lr_control=asdict(cfg))
    latest, best = (args.run_dir/name for name in ('latest.pt','best.pt'))
    done = 0

    def event(kind, **extra):
        if rank == 0:
            record = dict(time=T.now(),event=kind,updates=done,total_updates=cfg.total,**extra)
            T.emit(args.run_dir,record)
            T.atomic_json(args.run_dir/'run_status.json',record)

    def validate():
        try:
            values = T.evaluate(module, fixed, validation, args, rank, device)
        except ValueError as exc:
            if not str(exc).startswith('Invalid validation metrics'):
                raise
            module.train()
            return None, math.inf
        score = sum(w * values[k]['coordinate_rmsd_A'] for k,w in WEIGHTS.items())
        return values, score

    def snapshot(is_best=False):
        check_optimizer(optimizer,598657+done)
        if rank == 0:
            epoch, step = cursor(done)
            T.atomic_checkpoint(latest,dict(signature=signature,model=module.state_dict(),
                optimizer=optimizer.state_dict(),next_epoch=epoch,next_step=step,updates=done,
                best_mse=best_mse,adaptive=asdict(policy)))
            if is_best:
                pin_best(latest,best)
        dist.barrier()

    def restore(path, resume=False):
        payload = torch.load(path, map_location='cpu',weights_only=True,mmap=True)
        sig = dict(payload['signature'])
        if resume:
            signature['continuation'] = sig['continuation']
        check_signature(sig, signature, cfg, payload['updates'])
        if sig['continuation']['updates_before_phase'] != 598657:
            raise ValueError('Mismatched continuation state')
        count = payload['updates']
        if (payload['next_epoch'],payload['next_step']) != cursor(count):
            raise ValueError('Invalid training cursor')
        module.load_state_dict(payload['model'],strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        optimizer.zero_grad(set_to_none=True)
        check_optimizer(optimizer,598657+count)
        state = Policy(**payload['adaptive'])
        if state.best_step > count:
            raise ValueError('Invalid best checkpoint cursor')
        dist.barrier()
        return count, state, payload['best_mse']

    def mse(values):
        return sum(w * values[k]['mse_xyz'] for k,w in WEIGHTS.items())

    if args.resume:
        done, policy, best_mse = restore(latest,True)
        if policy.best_step == done:
            if rank == 0 and (not best.exists() or not latest.samefile(best)):
                pin_best(latest,best)
            dist.barrier()
        if not best.exists():
            raise FileNotFoundError('Missing validation checkpoint')
        if done < cfg.restart_at and policy.lr(cfg,done) != cfg.floor:
            raise ValueError('Epoch-13 continuation must be at the floor')
        event('schedule_resume',adam_step=598657+done,optimizer_states=len(optimizer.state),
              cursor=cursor(done),next_lr=policy.lr(cfg,done) if done<cfg.total else None,
              epoch14_start=cfg.restart_at+1,epoch14_peak_step=cfg.restart_at+cfg.restart_warmup,
              lr_control=asdict(cfg),adaptive=asdict(policy))
    else:
        if latest.exists() or best.exists() or args.continue_from is None:
            raise RuntimeError('Use --resume for an existing run')
        # Validate the original dataset as well as all inherited model/optimizer fields.
        _,cont = T.load_continuation(args,old_recipe,module,optimizer)
        signature['continuation'] = cont
        if cont['updates_before_phase'] != 598657 or any(g['lr'] != cfg.start for g in optimizer.param_groups):
            raise ValueError('Wrong epoch-12 optimizer')
        check_optimizer(optimizer,598657)
        event('restored_epoch12',continuation=cont,optimizer_states=len(optimizer.state),
              source_lr=cfg.start,epoch_steps=lengths)
        values, rmsd = validate()
        if not values or any(values[k]['target_atoms'] != count or
                abs(values[k]['coordinate_rmsd_A']-target) > .003 for k,(count,target) in BASELINE.items()):
            raise ValueError(f'Fixed validation baseline was not reproduced: {values}')
        best_mse = mse(values)
        policy = Policy(rmsd)
        event('baseline',epoch=12,validation=values,weighted_rmsd_A=rmsd)
        snapshot(True)
        # Verify the actual on-disk recovery path on all ranks before the first update.
        restored, saved, stored_mse = restore(best)
        if restored != 0 or policy != saved or stored_mse != best_mse:
            raise RuntimeError('Checkpoint round trip failed')
        event('preflight_passed',adam_step=598657,optimizer_states=len(optimizer.state),
              roundtrip=True,validation=values,lr0=policy.lr(cfg,0),
              warmup_peak=policy.lr(cfg,cfg.warmup-1),end_lr=policy.lr(cfg,cfg.total-1))

    event('training_started',signature=signature,epoch_steps=lengths,starting_epoch=13+cursor(done)[0],
          resume=args.resume,best_weighted_rmsd_A=policy.best)
    model.train()
    resumed_at = done if args.resume else -1
    torch.cuda.reset_peak_memory_stats(device)
    while done < cfg.total:
        epoch, start = cursor(done)
        ids, offsets = plans[epoch]
        sums = torch.zeros(5,dtype=torch.float64,device=device)
        tick = time.perf_counter()
        stream = T.batches(reader, ids, offsets, start, lengths[epoch], rank, args, 12+epoch)
        for step, batch, seed in stream:
            assert done == edges[epoch]+step
            lr = policy.lr(cfg,done)
            result = train_step(model,optimizer,batch,seed,lr,device,args.world_size)
            action = None
            if result is None:
                action = 'nonfinite_train'
                failed_at = done+1
            else:
                loss, count = result
                done += 1
                sums[0] += loss
                sums[1] += count
                sums[2] += len(batch['coords'])
                sums[3] += batch['structure_tokens']
                sums[4] += batch['pdb_tokens']
                boundary = done == edges[epoch+1]
                need_eval = done % cfg.interval == 0 or boundary
                post_resume = args.resume and done == resumed_at + 1
                log = (done in (1,10,cfg.restart_at+1,cfg.restart_at+cfg.restart_warmup)
                       or post_resume or done % args.log_every == 0 or need_eval)
                halt = False
                if log:
                    dist.all_reduce(sums)
                    err, atoms, tokens, struct, pdb = sums.tolist()
                    elapsed = time.perf_counter()-tick
                    if not (atoms > 0 and math.isfinite(err)):
                        raise ValueError('Invalid training statistics')
                    event('train',epoch=13+epoch,step=step+1,steps_in_epoch=lengths[epoch],lr=lr,
                          mse_xyz=err/(3*atoms),coordinate_rmsd_A=math.sqrt(err/atoms),
                          input_tokens_per_second=tokens/elapsed,pdb_token_fraction=pdb/max(1,struct),
                          peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30)
                    sums.zero_()
                    stop_flag = torch.tensor(int(stopped['requested']),dtype=torch.int32,device=device)
                    dist.all_reduce(stop_flag,op=dist.ReduceOp.MAX)
                    halt = bool(stop_flag.item())
                if need_eval:
                    begin = time.perf_counter()
                    values, score = validate()
                    action, improved = policy.observe(cfg,done,score)
                    if improved:
                        best_mse = mse(values)
                    if action in ('diverged','nonfinite'):
                        failed_at = done
                        event('recovery_trigger',reason=action,epoch=13+epoch,lr=lr,validation=values,
                              best_step=policy.best_step,best_weighted_rmsd_A=policy.best)
                    else:
                        snapshot(improved)
                        if done == cfg.restart_at:
                            if rank == 0:
                                pin_best(latest, args.run_dir/'epoch13.pt')
                            dist.barrier()
                        event('epoch_complete' if boundary else 'validation',epoch=13+epoch,
                              lr=lr,next_lr=policy.lr(cfg,done) if done<cfg.total else None,
                              validation=values,weighted_rmsd_A=score,action=action,
                              improved=improved,adaptive=asdict(policy),seconds=time.perf_counter()-begin)
                elif done==args.log_every or halt or post_resume:
                    snapshot()
                if action not in ('diverged','nonfinite'):
                    if halt:
                        event('stopped',epoch=13+epoch,step=step+1)
                        return
                    if log:
                        tick=time.perf_counter()
                    continue

            # Close the background reader before rewinding. Never skip or count a rejected update.
            stream.close()
            path = best if action=='diverged' else latest
            saved_step, stored, stored_mse = restore(path)
            if (action=='diverged' and saved_step != policy.best_step) or stored.best_step != policy.best_step:
                raise ValueError('Recovery would invalidate the selected model')
            policy.rollback(cfg,failed_at,saved_step,lr)
            done = saved_step
            best_mse = stored_mse
            snapshot()
            event('rollback',reason=action,from_update=failed_at,restored=str(path),
                  previous_lr=lr,next_lr=policy.lr(cfg,done),adaptive=asdict(policy))
            break
    event('complete',epochs=14,phase_epochs=2,best_weighted_rmsd_A=policy.best,
          best_step=policy.best_step,adaptive=asdict(policy))


def main():
    args=T.arguments()
    rank=int(os.environ['RANK'])
    if int(os.environ['WORLD_SIZE']) != args.world_size:
        raise ValueError('GPU count mismatch')
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    dist.init_process_group('nccl',timeout=timedelta(minutes=30),device_id=device)
    stopped={'requested':False}
    def request_stop(sig,frame):
        stopped['requested']=True
    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    try:
        run(args,rank,device,stopped)
    except BaseException as exc:
        if rank==0:
            T.atomic_json(args.run_dir/'run_status.json',dict(time=T.now(),event='failed',
                error=str(exc),traceback=traceback.format_exc(limit=15)))
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
