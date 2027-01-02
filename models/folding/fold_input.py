"""Input-only Fold adapter for the verified four-GPU recipe."""
import hashlib
import json
import os
import resource
import runpy
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import numpy as np
import optimized
from fold_data import Reader

WORKERS = 4
AHEAD = 48


class SharedReader(Reader):
    """Lazy shared maps: hold strong references independently of the small original LRU."""
    def __init__(self, *args):
        super().__init__(*args)
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        needed = max(32768, len(self.paths)*5+2048)
        if soft < needed:
            resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
        self.maps = {}
        self.lock = Lock()

    def files(self, s):
        with self.lock:
            if s not in self.maps:
                fields = super().files(s)
                arrays = tuple(np.asarray(x) if isinstance(x, np.ndarray) else x for x in fields)
                assert all(not a.flags.writeable for a in arrays if isinstance(a, np.ndarray))
                self.maps[s] = arrays
            return self.maps[s]


class ParallelCorpus(optimized.TrainingCorpus):
    def __init__(self):
        super().__init__()
        self.worker.shutdown()
        self.reader = SharedReader(self.paths, self.starts, self.widths, self.split, 1)

    def stream(self, ep, start, stop, rank):
        self.open(ep)
        pending = deque()
        waited, worst = 0., 0.
        tick = time.monotonic()
        with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="input") as pool:
            for i in range(start, min(start+AHEAD, stop)):
                pending.append(pool.submit(self.fetch, ep, i, rank))
            for i in range(start, stop):
                t = time.monotonic()
                raw = pending.popleft().result()
                dt = time.monotonic()-t
                waited += dt
                worst = max(worst, dt)
                if i+AHEAD < stop:
                    pending.append(pool.submit(self.fetch, ep, i+AHEAD, rank))
                if i == start or (i+1-start) % 50 == 0 or i+1 == stop:
                    print(json.dumps(dict(event="input_wait", epoch=ep, rank=rank, offset=i+1,
                                          wait=waited, worst=worst, wall=time.monotonic()-tick,
                                          ready=sum(f.done() for f in pending))), flush=True)
                    waited, worst, tick = 0., 0., time.monotonic()
                yield raw


if __name__ == "__main__":
    assert sys.argv[1:] == ["--resume"] and __debug__
    assert os.environ["WORLD_SIZE"] == "4"
    if os.environ["LOCAL_RANK"] == "0":
        print(json.dumps(dict(event="parallel_input", workers=WORKERS, ahead=AHEAD,
                              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())), flush=True)
    optimized.TrainingCorpus = ParallelCorpus
    runpy.run_path("code/train.py", run_name="__main__")
