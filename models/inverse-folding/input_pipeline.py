"""H100 input-only adapter. The original trainer still signs and loads the checkpoint."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
import torch
from reader import Reader, Epoch

WORKERS = 16
AHEAD = 32


class MappedReader(Reader):
    """Open each validated shard once. Share only immutable arrays between workers."""
    def __init__(self):
        t = time.monotonic()
        super().__init__()
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        needed = max(32768, 5 * len(self.names) + 2048)
        if soft < needed:
            resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
        # Keep the original offset, shape and split checks. np.asarray is a view
        # over the read-only memmap, so slice operations create no new mappings.
        tables = []
        for i in range(len(self.names)):
            arrays = super().get(i)
            views = tuple(None if a is None else np.asarray(a) for a in arrays)
            assert all(a is None or not a.flags.writeable for a in views)
            tables.append(views)
        self.tables = tuple(tables)
        self.files.clear()
        print(json.dumps(dict(event="mappings", shards=len(tables),
                              seconds=time.monotonic()-t,
                              descriptors=len(os.listdir("/proc/self/fd")))), flush=True)

    def get(self, i):
        return self.tables[i]


def ordered_batches(corpus, plan, epoch, start, stop, workers=WORKERS, ahead=AHEAD):
    """Parallel disk requests, bounded queue, original order including accumulation."""
    assert 0 <= start <= stop <= plan.steps and 1 <= workers <= ahead
    def pair(i):
        return [corpus.train_batch(plan.at(k), epoch, k) for k in (2*i, 2*i+1)]
    queue = deque()
    tick = time.monotonic()
    stalled = 0.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="load") as pool:
        for i in range(start, min(stop, start+ahead)):
            queue.append(pool.submit(pair, i))
        for i in range(start, stop):
            t = time.monotonic()
            batch = queue.popleft().result()
            stalled += time.monotonic()-t
            if i + ahead < stop:
                queue.append(pool.submit(pair, i+ahead))
            if i == start or (i+1) % 50 == 0 or i+1 == stop:
                print(json.dumps(dict(event="input_wait", epoch=epoch, through=i+1,
                                      seconds=stalled, wall=time.monotonic()-tick,
                                      ready=sum(f.done() for f in queue))), flush=True)
                tick = time.monotonic()
                stalled = 0.
            yield batch


def resume():
    import train
    if sys.argv[1:] != ["--resume"] or not Path("logs/ready.json").is_file():
        raise RuntimeError("Existing checked run with --resume required")
    torch.set_num_threads(4)
    train.smoke = False
    # Keep the trainer, splits, RNG-by-step, validation and checkpoint I/O intact.
    train.Reader = MappedReader

    class FastInputRun(train.Run):
        def stream(self, plan, start, stop):
            return ordered_batches(self.corpus, plan, self.current["epoch"], start, stop)

    try:
        runner = FastInputRun()
        train.record("loader_resume", **runner.current, workers=WORKERS, ahead=AHEAD,
                     signature=runner.signature, loader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        runner.train(False)
    except BaseException as exc:
        train.record("failed", error=repr(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    resume()
