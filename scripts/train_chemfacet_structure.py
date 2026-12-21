"""Train the ChemFacet coordinate-only encoder on the packed structure dataset."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from molecular_structure_model import MolecularStructureModel, make_coordinate_inputs
from protein_structure_batches import StructureBatchReader
from protein_structure_plan import MAX_CONTEXT, MAX_COORD_TOKENS, StructureIndex, build_epoch, validation
from train_chemfacet_protein import atomic_checkpoint, atomic_json, emit, learning_rate, now


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--token-budget', type=int, default=32768)
    parser.add_argument('--world-size', type=int, default=4)
    parser.add_argument('--pdb-fraction', type=float, default=.10)
    parser.add_argument('--start-lr', type=float)
    parser.add_argument('--peak-lr', type=float, default=3e-4)
    parser.add_argument('--min-lr', type=float, default=3e-5)
    parser.add_argument('--warmup-updates', type=int, default=3000)
    parser.add_argument('--epoch-offset', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--activation-checkpointing', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-plans', action='store_true')
    mode.add_argument('--benchmark-updates', type=int, default=0)
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--continue-from', type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.world_size < 1 or args.token_budget < MAX_CONTEXT:
        parser.error('At least one epoch and an adequate physical token budget are required.')
    if not 0 < args.pdb_fraction < 1 or not 0 < args.min_lr <= args.peak_lr:
        parser.error('Invalid experimental-structure fraction or learning rate.')
    if min(args.warmup_updates, args.benchmark_updates, args.seed, args.epoch_offset) < 0 or min(args.log_every, args.save_every) < 1:
        parser.error('Invalid update intervals, epoch offset, or seed.')
    if args.start_lr is not None and (not 0 < args.start_lr <= args.peak_lr or args.warmup_updates < 2):
        parser.error('--start-lr must be positive and at most --peak-lr, with at least two warmup updates.')
    if args.continue_from is not None or (args.resume and args.epoch_offset):
        if args.start_lr is None or not args.epoch_offset:
            parser.error('Continuing a completed phase requires --start-lr and a positive --epoch-offset.')
    elif not (args.prepare_plans or args.benchmark_updates) and (args.start_lr is not None or args.epoch_offset):
        parser.error('--start-lr and --epoch-offset require --continue-from or --resume for training.')
    return args


def plan_path(args, epoch):
    return args.run_dir / 'plans' / f'epoch-{epoch + 1:02d}'


def declaration(args):
    with (args.data_dir / 'manifest.json').open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    signature = {
        'dataset_manifest_sha256': digest,
        'epochs': args.epochs, 'world_size': args.world_size, 'token_budget_per_gpu': args.token_budget,
        'seed': args.seed, 'pdb_token_fraction': args.pdb_fraction, 'max_context': MAX_CONTEXT,
        'register_tokens': 8, 'mask_range': [.3, .9], 'peak_lr': args.peak_lr,
        'min_lr': args.min_lr, 'warmup_updates': args.warmup_updates,
        'activation_checkpointing': args.activation_checkpointing,
        'loss': 'visible-centered, randomly rotated MSE of hidden, valid coordinate slots',
    }
    if args.epoch_offset or args.start_lr is not None:
        signature.update(epoch_offset=args.epoch_offset, start_lr=args.start_lr)
    return signature


def prepare(args):
    index = StructureIndex(args.data_dir)
    for epoch in range(args.epoch_offset, args.epoch_offset + args.epochs):
        meta = build_epoch(index, args.seed, epoch, args.token_budget, args.world_size, plan_path(args, epoch),
                           pdb_fraction=args.pdb_fraction)
        emit(args.run_dir, {'event': 'plan_complete', 'epoch': epoch + 1, 'plan': meta})


def load_plan(args, epoch):
    path = plan_path(args, epoch)
    ids = np.load(path / 'records.npy', mmap_mode='r', allow_pickle=False)
    offsets = np.load(path / 'offsets.npy', mmap_mode='r', allow_pickle=False)
    if len(offsets) <= 1 or (len(offsets) - 1) % args.world_size or offsets[0] != 0 or offsets[-1] != len(ids):
        raise ValueError(f'Bad packed epoch plan: {path}')
    return ids, offsets


def random_seed(seed, epoch, step, rank):
    return (seed + epoch * 883226509 + step * 174763 + rank * 1009) % (2**63 - 1)


def batches(reader, ids, offsets, first, last, rank, args, epoch):
    def read(step):
        micro = step * args.world_size + rank
        records = ids[offsets[micro]:offsets[micro + 1]]
        seed = random_seed(args.seed, epoch, step, rank)
        batch = reader.read_batch(records, seed)
        if len(batch['coords']) > args.token_budget or batch['max_seqlen'] > MAX_CONTEXT:
            raise ValueError('The packed batch exceeds the physical token or context limit.')
        return batch, seed

    if first >= last:
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(read, first)
        for step in range(first, last):
            result = pending.result()
            if step + 1 < last:
                pending = executor.submit(read, step + 1)
            yield step, *result


def to_device(batch, device):
    keys = ('coords', 'atom_mask', 'positions', 'cu_seqlens', 'register_indices', 'target_indices')
    return [torch.from_numpy(batch[key]).pin_memory().to(device, non_blocking=True) for key in keys]


def loss_and_count(model, batch, seed, device):
    coords, mask, positions, cu, regs, targets = to_device(batch, device)
    features, truth, valid = make_coordinate_inputs(coords, mask, cu, regs, targets, seed ^ 0xE374A199)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prediction = model(features, positions, cu, batch['max_seqlen'], regs, targets)
    error = (prediction.float() - truth).square()
    return (error * valid.unsqueeze(-1)).sum(), valid.sum()


def update(model, optimizer, batch, seed, lr, device, world):
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    loss, count = loss_and_count(model, batch, seed, device)
    global_count = count.detach().clone()
    dist.all_reduce(global_count)
    (loss * (world / (3 * global_count.clamp_min(1)))).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach(), count.detach()


@torch.no_grad()
def evaluate(module, reader, validation_plan, args, rank, device):
    module.eval()
    result = {}
    for source, groups in validation_plan.items():
        local = torch.zeros(2, dtype=torch.float64, device=device)
        for i in range(rank, len(groups), args.world_size):
            seed = random_seed(args.seed ^ 0x20DDE3, 0, i, 0)
            item = reader.read_batch(groups[i], seed, mask_min=.6, mask_max=.6)
            loss, count = loss_and_count(module, item, seed, device)
            local[0] += loss
            local[1] += count
        dist.all_reduce(local)
        sum_squared, atom_count = local.tolist()
        if not atom_count or not math.isfinite(sum_squared):
            raise ValueError(f'Invalid validation metrics for {source}: {sum_squared} / {atom_count}')
        result[source] = {'mse_xyz': sum_squared / (3 * atom_count),
                          'coordinate_rmsd_A': math.sqrt(sum_squared / atom_count),
                          'target_atoms': int(atom_count)}
    module.train()
    return result


def peak(device):
    result = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
                          dtype=torch.int64, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result.tolist()


def benchmark(args, model, optimizer, reader, index, plan, rank, device):
    ids, offsets = plan
    count = min(args.benchmark_updates, (len(offsets) - 1) // args.world_size)
    times = []
    token_count = torch.zeros(1, dtype=torch.int64, device=device)
    dist.barrier()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step, batch, seed in batches(reader, ids, offsets, 0, count, rank, args, args.epoch_offset):
        loss, n = update(model, optimizer, batch, seed, args.peak_lr, device, args.world_size)
        torch.cuda.synchronize(device)
        if step >= min(3, count - 1):
            times.append(time.perf_counter() - started)
            token_count += len(batch['coords'])
        actual_loss = torch.stack((loss, n.to(loss.dtype)))
        dist.all_reduce(actual_loss)
        if not torch.isfinite(actual_loss[0]).item() or not actual_loss[1].item():
            raise ValueError('Nonfinite or empty loss in actual-batch benchmark.')
        if rank == 0:
            emit(args.run_dir, {'event': 'benchmark_step', 'step': step + 1,
                               'mse_xyz': float((actual_loss[0] / (3 * actual_loss[1])).item())})
        started = time.perf_counter()
    dist.all_reduce(token_count)
    allocated, reserved = peak(device)
    wall = torch.tensor([sum(times)], dtype=torch.float64, device=device)
    dist.all_reduce(wall, op=dist.ReduceOp.MAX)
    stress_width = 0
    records_per_rank = args.token_budget // MAX_CONTEXT
    long_rows = np.unique(ids[index.lengths[ids] >= MAX_COORD_TOKENS])
    if len(long_rows) < records_per_rank * args.world_size:
        raise ValueError('Need one full-context training example per GPU for the benchmark.')
    if len(long_rows) >= records_per_rank * args.world_size:
        seed = random_seed(args.seed, args.epoch_offset, count, rank)
        rows = long_rows[rank * records_per_rank:(rank+1) * records_per_rank]
        item = reader.read_batch(rows, seed)
        stress_width = len(item['coords'])
        if item['max_seqlen'] != MAX_CONTEXT or stress_width != args.token_budget:
            raise ValueError('Expected a full-context stress test.')
        dist.barrier()
        torch.cuda.synchronize(device)
        stress_start = time.perf_counter()
        loss, n = update(model, optimizer, item, seed, args.peak_lr, device, args.world_size)
        actual_loss = torch.stack((loss, n.to(loss.dtype)))
        dist.all_reduce(actual_loss)
        if not torch.isfinite(actual_loss[0]).item() or not actual_loss[1].item():
            raise ValueError('Nonfinite or empty loss in long-context benchmark.')
    stress_wall = torch.tensor([time.perf_counter() - stress_start], device=device)
    dist.all_reduce(stress_wall, op=dist.ReduceOp.MAX)
    stress_allocated, stress_reserved = peak(device)
    if rank == 0:
        result = {'event': 'benchmark_complete', 'updates': count, 'timed_updates': len(times),
                  'input_tokens_per_second': int(token_count.item()) / float(wall.item()),
                  'peak_allocated_bytes': allocated, 'peak_reserved_bytes': reserved,
                  'long_context_batch_tokens_per_gpu': stress_width,
                  'max_context': MAX_CONTEXT, 'full_context_seconds': stress_wall.item(),
                  'peak_with_long_context_allocated_bytes': stress_allocated,
                  'peak_with_long_context_reserved_bytes': stress_reserved,
                  'world_size': args.world_size, 'physical_token_budget': args.token_budget,
                  'activation_checkpointing': args.activation_checkpointing}
        emit(args.run_dir, result)
        atomic_json(args.run_dir / 'preflight.json', result)


def load_continuation(args, signature, module, optimizer):
    path = args.continue_from.resolve()
    if path.parent == args.run_dir.resolve():
        raise ValueError('A continuation must use a different run directory than its source checkpoint.')
    before = path.stat()
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('The continuation checkpoint changed while loading.')

    source = state['signature']
    preserved_fields = (
        'dataset_manifest_sha256', 'world_size', 'token_budget_per_gpu',
        'seed', 'pdb_token_fraction', 'max_context', 'register_tokens',
        'mask_range', 'activation_checkpointing', 'loss',
    )
    for field in preserved_fields:
        # The sole allowed context change is the planned 8K -> 32K rollover.
        if (field == 'max_context' and args.epoch_offset == 11
                and source.get(field) == 8192 and signature[field] == 32768):
            continue
        if source.get(field) != signature[field]:
            raise ValueError(f'Continuation checkpoint differs in {field}.')

    epochs_before_phase = source.get('epoch_offset', 0) + source['epochs']
    if (
        state['next_epoch'] != source['epochs'] or state['next_step'] != 0
        or state['updates'] < 1 or not math.isfinite(state['best_mse'])
    ):
        raise ValueError('The continuation checkpoint must be from the end of a completed phase.')
    if epochs_before_phase != args.epoch_offset:
        raise ValueError(f'The continuation checkpoint requires --epoch-offset {epochs_before_phase}.')
    prior = source.get('continuation', {})
    updates_before_phase = prior.get('updates_before_phase', 0) + state['updates']

    saved_optimizer = state['optimizer']
    saved_groups = saved_optimizer['param_groups']
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError('The continuation checkpoint has incompatible AdamW parameter groups.')
    optimizer_states = saved_optimizer['state']
    param_ids = set()
    for saved_group, current_group in zip(saved_groups, optimizer.param_groups, strict=True):
        if any(saved_group[field] != current_group[field] for field in ('betas', 'eps', 'weight_decay', 'fused')):
            raise ValueError('The continuation checkpoint has incompatible AdamW settings.')
        for param_id, param in zip(saved_group['params'], current_group['params'], strict=True):
            moments = optimizer_states.get(param_id, {})
            if (
                not {'step', 'exp_avg', 'exp_avg_sq'} <= moments.keys()
                or moments['exp_avg'].shape != param.shape
                or moments['exp_avg_sq'].shape != param.shape
                or float(moments['step']) != updates_before_phase
            ):
                raise ValueError('The continuation checkpoint has missing or incompatible AdamW moments.')
            param_ids.add(param_id)
    if param_ids != optimizer_states.keys():
        raise ValueError('The continuation checkpoint has unexpected AdamW state.')

    module.load_state_dict(state['model'])
    optimizer.load_state_dict(saved_optimizer)
    return state['best_mse'], {
        'checkpoint': str(path), 'bytes': after.st_size, 'mtime_ns': after.st_mtime_ns,
        'epochs_before_phase': epochs_before_phase, 'updates_before_phase': updates_before_phase,
        'source_max_context': source['max_context'], 'source_best_mse': state['best_mse'],
    }


def run_training(args, module, model, optimizer, reader, index, plans, rank, device, stop):
    signature = declaration(args)
    epoch_steps = [(len(offsets) - 1) // args.world_size for _, offsets in plans]
    total_updates = sum(epoch_steps)
    if not 0 <= args.warmup_updates < total_updates:
        raise ValueError('Warmup must be shorter than the planned training run.')
    if args.start_lr is not None and total_updates - args.warmup_updates < 2:
        raise ValueError('At least two updates after warmup are required for cosine decay.')
    latest = args.run_dir / 'latest.pt'
    evaluated = validation(index, args.seed, args.token_budget)
    completed = first_epoch = first_step = 0
    best_mse = math.inf
    if args.resume:
        state = torch.load(latest, map_location='cpu', weights_only=False)
        saved_signature = dict(state['signature'])
        continuation = saved_signature.pop('continuation', None)
        if saved_signature != signature or bool(continuation) != bool(args.epoch_offset):
            raise ValueError('The checkpoint configuration or dataset differs from this launch.')
        if continuation is not None:
            signature['continuation'] = continuation
        module.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        first_epoch, first_step = state['next_epoch'], state['next_step']
        completed, best_mse = state['updates'], state['best_mse']
        if completed != sum(epoch_steps[:first_epoch]) + first_step:
            raise ValueError('Checkpoint cursor is incompatible with the epoch plans.')
    elif latest.exists():
        raise FileExistsError('A checkpoint already exists. Use --resume to continue it.')
    elif args.continue_from is not None:
        if (args.run_dir / 'best.pt').exists():
            raise FileExistsError('A best checkpoint already exists in the continuation run directory.')
        best_mse, signature['continuation'] = load_continuation(args, signature, module, optimizer)

    def save(epoch, step, make_best=False):
        if rank == 0:
            payload = {'signature': signature, 'model': module.state_dict(), 'optimizer': optimizer.state_dict(),
                       'next_epoch': epoch, 'next_step': step, 'updates': completed, 'best_mse': best_mse}
            atomic_checkpoint(latest, payload)
            if make_best:
                atomic_checkpoint(args.run_dir / 'best.pt', payload)
        dist.barrier()

    def event(kind, **fields):
        if rank == 0:
            value = {'event': kind, 'time': now(), 'updates': completed, 'total_updates':total_updates, **fields}
            emit(args.run_dir, value)
            atomic_json(args.run_dir / 'run_status.json', value)

    if args.continue_from is not None and signature['continuation']['source_max_context'] != MAX_CONTEXT:
        # Compare epoch 12 to epoch 11 using identical 32K validation batches and masks.
        baseline = evaluate(module, reader, evaluated, args, rank, device)
        best_mse = ((1 - args.pdb_fraction) * baseline['esmfold2']['mse_xyz']
                    + args.pdb_fraction * baseline['pdb']['mse_xyz'])
        event('context_baseline', epoch=args.epoch_offset, max_context=MAX_CONTEXT,
              validation=baseline, best_mse=best_mse)
    event('training_started', signature=signature, epoch_steps=epoch_steps,
          starting_epoch=args.epoch_offset + first_epoch + 1, epoch_offset=args.epoch_offset,
          updates_before_phase=signature.get('continuation', {}).get('updates_before_phase', 0),
          best_mse=best_mse if math.isfinite(best_mse) else None)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(first_epoch, args.epochs):
        global_epoch = args.epoch_offset + epoch
        start = first_step if epoch == first_epoch else 0
        ids, offsets = plans[epoch]
        sums = torch.zeros(5, device=device, dtype=torch.float64)
        t0 = time.perf_counter()
        for step, batch, seed in batches(reader, ids, offsets, start, epoch_steps[epoch], rank, args, global_epoch):
            lr = learning_rate(
                completed, total_updates, args.warmup_updates, args.peak_lr, args.min_lr,
                warmup_start=args.start_lr,
            )
            loss, count = update(model, optimizer, batch, seed, lr, device, args.world_size)
            completed += 1
            sums[0] += loss
            sums[1] += count
            sums[2] += len(batch['coords'])
            sums[3] += batch['structure_tokens']
            sums[4] += batch['pdb_tokens']
            if completed == 1 or completed % args.log_every == 0 or step + 1 == epoch_steps[epoch]:
                dist.all_reduce(sums)
                err, atoms, tokens, struct, pdb = sums.tolist()
                if not atoms or not math.isfinite(err):
                    raise ValueError(f'Nonfinite or empty training loss at update {completed}.')
                elapsed = time.perf_counter() - t0
                event('train', epoch=global_epoch + 1, step=step+1, steps_in_epoch=epoch_steps[epoch], lr=lr,
                      mse_xyz=err/(3*atoms), coordinate_rmsd_A=math.sqrt(err/atoms),
                      input_tokens_per_second=tokens/elapsed, pdb_token_fraction=pdb/max(1,struct),
                      peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30)
                sums.zero_()
                t0 = time.perf_counter()

                requested_stop = torch.tensor(int(stop['requested']), dtype=torch.int32, device=device)
                dist.all_reduce(requested_stop, op=dist.ReduceOp.MAX)
                if requested_stop.item():
                    save(epoch, step+1)
                    event('stopped', epoch=global_epoch + 1, step=step+1)
                    return
            if completed == args.log_every or completed % args.save_every == 0:
                save(epoch, step+1)
        values = evaluate(module, reader, evaluated, args, rank, device)
        score = (1 - args.pdb_fraction)*values['esmfold2']['mse_xyz'] + args.pdb_fraction*values['pdb']['mse_xyz']
        improved = score < best_mse
        if improved:
            best_mse = score
        save(epoch+1, 0, improved)
        event('epoch_complete', epoch=global_epoch + 1, validation=values, best_mse=best_mse)
    event('complete', epochs=args.epoch_offset + args.epochs, phase_epochs=args.epochs, best_mse=best_mse)


def main():
    args = arguments()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.prepare_plans:
        prepare(args)
        return
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if world != args.world_size:
        raise ValueError(f'Expected {args.world_size} GPUs, got {world}.')
    local = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30), device_id=device)
    stop = {'requested': False}

    def request_stop(signum, frame):
        stop['requested'] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        index = StructureIndex(args.data_dir)
        reader = StructureBatchReader(index)
        plans = [load_plan(args, epoch) for epoch in range(args.epoch_offset, args.epoch_offset + args.epochs)]
        module = MolecularStructureModel(max_context=MAX_CONTEXT,
                                         activation_checkpointing=args.activation_checkpointing).to(device)
        model = DDP(module, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
        matrices = [p for p in module.parameters() if p.ndim >= 2]
        vectors = [p for p in module.parameters() if p.ndim < 2]
        optimizer = torch.optim.AdamW([{'params': matrices, 'weight_decay': .05},
                                       {'params': vectors, 'weight_decay': 0.}],
                                      lr=args.peak_lr, betas=(.9,.95), eps=1e-8, fused=True)
        if args.benchmark_updates:
            benchmark(args, model, optimizer, reader, index, plans[0], rank, device)
        else:
            run_training(args, module, model, optimizer, reader, index, plans, rank, device, stop)
    except BaseException as exc:
        if rank == 0:
            atomic_json(args.run_dir/'run_status.json', {'event': 'failed', 'error': str(exc), 'time': now(),
                         'traceback': traceback.format_exc(limit=12)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
