"""Deadline-bound persistent subprocess transport for native RDKit augmentation.

Timeout/crash decisions are durable before a fallback is returned.  Replaying
the same (seed, UCI, epoch, occurrence) therefore uses the same original view,
even if a later worker would complete augmentation at a different speed.
"""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import selectors
import subprocess
import sys
import threading
import time
from typing import Sequence

from . import augmentation


PROJECT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 32 * 1024 * 1024
ISOLATED_REASONS = frozenset(("augmentation_timeout", "augmentation_worker_failed"))


class _DeadlineExpired(TimeoutError):
    pass


class _WorkerFailure(RuntimeError):
    pass


class IsolatedAugmentationClient:
    """One persistent RDKit subprocess per DataLoader worker.

    Construct inside the worker, not in its multiprocessing parent. Startup
    initializes RDKit/vocabulary with a separate 15-second budget. Individual
    record deadlines include IPC but exclude a replacement child's startup.
    ``worker_command`` and ``startup_timeout_seconds`` support isolated tests.
    """

    def __init__(self, audit_path: Path | str, timeout_seconds: float = 1.0, *,
                 worker_command: Sequence[str] | None = None,
                 startup_timeout_seconds: float = 15.0):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not math.isfinite(startup_timeout_seconds) or startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be finite and positive")
        if isinstance(worker_command, (str, bytes)):
            raise TypeError("worker_command must be an argument sequence, not a shell string")
        self.audit_path = Path(audit_path)
        self.timeout_seconds = float(timeout_seconds)
        self.startup_timeout_seconds = float(startup_timeout_seconds)
        self._command = list(worker_command) if worker_command is not None else [
            sys.executable, "-u", "-m", "src.augmentation_worker"]
        if not self._command:
            raise ValueError("worker_command cannot be empty")
        self._owner_pid = os.getpid()
        self._process: subprocess.Popen | None = None
        self._read_buffer = bytearray()
        self._io_thread: threading.Thread | None = None
        self._request_id = 0
        self._closed = False
        self._call_lock = threading.Lock()
        self._decisions: dict[tuple[int, int, int, int], dict] = {}
        self._load_audit()
        self._start_worker()
        atexit.register(self.close)

    @staticmethod
    def _key(arguments: dict) -> tuple[int, int, int, int]:
        return (arguments["seed"], arguments["uci"], arguments["epoch"], arguments["occurrence"])

    def _load_audit(self) -> None:
        if not self.audit_path.exists():
            return
        with self.audit_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    key = tuple(entry["key"])
                    if (entry["schema"] != 1 or len(key) != 4
                            or any(type(value) is not int or value < 0 for value in key)
                            or entry["reason"] not in ISOLATED_REASONS
                            or entry["augmentation_version"] != augmentation.AUGMENTATION_VERSION
                            or len(entry["smiles_sha256"]) != 64):
                        raise ValueError("Invalid augmentation audit entry")
                except Exception as exc:
                    raise RuntimeError(f"Invalid augmentation audit at {self.audit_path}:{line_number}") from exc
                previous = self._decisions.setdefault(key, entry)
                if previous["smiles_sha256"] != entry["smiles_sha256"]:
                    raise RuntimeError("Augmentation audit key refers to different source strings")

    def _persist_decision(self, arguments: dict, reason: str, detail: str) -> dict:
        key = self._key(arguments)
        entry = {"schema": 1, "key": list(key), "reason": reason,
                 "timeout_seconds": self.timeout_seconds,
                 "timestamp": datetime.now(timezone.utc).isoformat(),
                 "augmentation_version": augmentation.AUGMENTATION_VERSION,
                 "smiles_sha256": hashlib.sha256(arguments["smiles"].encode("utf-8")).hexdigest(),
                 "detail": detail[:240]}
        payload = (json.dumps(entry, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.audit_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            # One append prevents interleaved entries from distinct loader workers.
            if os.write(descriptor, payload) != len(payload):
                raise OSError("Incomplete augmentation audit append")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self._decisions[key] = entry
        return entry

    def _start_worker(self) -> None:
        if self._closed:
            raise RuntimeError("Isolated augmentation client is closed")
        if os.getpid() != self._owner_pid:
            raise RuntimeError("Construct IsolatedAugmentationClient inside each DataLoader worker")
        environment = os.environ.copy()
        environment["UNICHEM_AUGMENT_PARENT_PID"] = str(self._owner_pid)
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[variable] = "1"
        self._read_buffer.clear()
        try:
            self._process = subprocess.Popen(
                self._command, cwd=str(PROJECT), env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            if os.name == "posix":
                os.set_blocking(self._process.stdin.fileno(), False)
                os.set_blocking(self._process.stdout.fileno(), False)
            message = self._exchange(None, self.startup_timeout_seconds)
            if message.get("type") != "ready" or message.get("protocol") != PROTOCOL_VERSION:
                raise RuntimeError(f"Augmentation worker startup failed: {message.get('detail', message)!r}")
        except BaseException as exc:
            self._drop_worker()
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise RuntimeError(f"Cannot initialize isolated augmentation worker: {exc}") from exc

    def _exchange_posix(self, payload: bytes | None, timeout: float) -> bytes:
        process = self._process
        if process is None:
            raise _WorkerFailure("Augmentation worker is not running")
        output_fd = process.stdout.fileno()
        input_fd = process.stdin.fileno()
        written = 0
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(output_fd, selectors.EVENT_READ)
            if payload:
                selector.register(input_fd, selectors.EVENT_WRITE)
            while True:
                newline = self._read_buffer.find(b"\n")
                if newline >= 0:
                    line = bytes(self._read_buffer[:newline])
                    del self._read_buffer[:newline + 1]
                    return line
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _DeadlineExpired(f"Augmentation exceeded {timeout:g} seconds")
                events = selector.select(remaining)
                if not events:
                    raise _DeadlineExpired(f"Augmentation exceeded {timeout:g} seconds")
                for key, _ in events:
                    if key.fd == input_fd:
                        try:
                            amount = os.write(input_fd, payload[written:])
                        except BlockingIOError:
                            continue
                        written += amount
                        if written == len(payload):
                            selector.unregister(input_fd)
                    else:
                        try:
                            chunk = os.read(output_fd, 65536)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            raise _WorkerFailure(f"Augmentation worker closed output (exit={process.poll()})")
                        self._read_buffer.extend(chunk)
                        if len(self._read_buffer) > MAX_FRAME_BYTES:
                            raise _WorkerFailure("Augmentation worker exceeded the IPC frame limit")

    def _exchange_windows(self, payload: bytes | None, timeout: float) -> bytes:
        # Windows selectors cannot wait on anonymous pipes. This fallback is
        # for portable tests; the Linux production path above creates no threads.
        process = self._process
        if process is None:
            raise _WorkerFailure("Augmentation worker is not running")
        results: queue.Queue = queue.Queue(maxsize=1)

        def exchange():
            try:
                if payload:
                    process.stdin.write(payload)
                    process.stdin.flush()
                line = process.stdout.readline(MAX_FRAME_BYTES + 1)
                if not line or not line.endswith(b"\n") or len(line) > MAX_FRAME_BYTES:
                    raise _WorkerFailure("Augmentation worker returned an incomplete/oversized frame")
                results.put((True, line[:-1]))
            except BaseException as exc:
                results.put((False, exc))

        self._io_thread = threading.Thread(target=exchange, daemon=True)
        self._io_thread.start()
        try:
            succeeded, value = results.get(timeout=timeout)
        except queue.Empty as exc:
            raise _DeadlineExpired(f"Augmentation exceeded {timeout:g} seconds") from exc
        if not succeeded:
            raise _WorkerFailure(str(value)) from value
        return value

    def _exchange(self, payload: bytes | None, timeout: float) -> dict:
        try:
            line = (self._exchange_posix(payload, timeout) if os.name == "posix"
                    else self._exchange_windows(payload, timeout))
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError("IPC response is not an object")
            return message
        except _DeadlineExpired:
            raise
        except Exception as exc:
            raise _WorkerFailure(f"Invalid/failed augmentation IPC: {exc}") from exc

    def _drop_worker(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if os.getpid() == self._owner_pid:
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        thread, self._io_thread = self._io_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.2)
        self._read_buffer.clear()

    @staticmethod
    def _fallback(arguments: dict, entry: dict) -> dict:
        if entry["smiles_sha256"] != hashlib.sha256(arguments["smiles"].encode("utf-8")).hexdigest():
            raise RuntimeError("Audited augmentation visit no longer matches its source SMILES")
        original_arguments = dict(arguments)
        original_arguments["augment"] = False
        result = augmentation.encode_record(**original_arguments)
        result.update(reason=entry["reason"], used_original=True, changed=False,
                      fallback=True, detail=entry["detail"])
        return result

    def encode_record(self, uci: int, smiles: str, epoch: int,
                      seed: int = augmentation.DEFAULT_SEED, augment: bool = True,
                      occurrence: int = 0) -> dict:
        if not isinstance(smiles, str) or not isinstance(augment, bool):
            raise TypeError("smiles must be a string and augment must be a bool")
        view_seed = augmentation.record_seed(uci, epoch, seed, occurrence)
        arguments = {"uci": int(uci), "smiles": smiles, "epoch": int(epoch),
                     "seed": int(seed), "augment": augment, "occurrence": int(occurrence)}
        with self._call_lock:
            if self._closed or os.getpid() != self._owner_pid:
                raise RuntimeError("Augmentation client is closed or belongs to another process")
            if not augment:
                return augmentation.encode_record(**arguments)
            previous = self._decisions.get(self._key(arguments))
            if previous is not None:
                return self._fallback(arguments, previous)
            if self._process is None:
                self._start_worker()  # dependency/startup failures must remain fatal
            self._request_id += 1
            request_id = self._request_id
            payload = (json.dumps({"type": "encode", "request_id": request_id,
                                   "record": arguments}, ensure_ascii=True,
                                  separators=(",", ":")) + "\n").encode("ascii")
            try:
                message = self._exchange(payload, self.timeout_seconds)
                if message.get("request_id") != request_id:
                    raise _WorkerFailure("Augmentation worker response ID mismatch")
                if message.get("type") == "record_error":
                    if message.get("error_type") == "OriginalEncodingError":
                        raise augmentation.OriginalEncodingError(message.get("detail", "Original record encoding failed"))
                    raise _WorkerFailure(message.get("detail", "Augmentation worker record error"))
                result = message.get("result")
                if (message.get("type") != "result" or not isinstance(result, dict)
                        or result.get("uci") != arguments["uci"]
                        or result.get("augmentation_seed") != view_seed
                        or not isinstance(result.get("ids"), list)
                        or len(result["ids"]) < 3 or result["ids"][0] != 1 or result["ids"][-1] != 2
                        or not isinstance(result.get("smiles"), str)
                        or not isinstance(result.get("reason"), str)
                        or any(type(result.get(key)) is not bool for key in ("changed", "used_original", "fallback"))):
                    raise _WorkerFailure("Augmentation worker returned an invalid encoded record")
                return result
            except augmentation.OriginalEncodingError:
                raise
            except (_DeadlineExpired, _WorkerFailure) as exc:
                reason = "augmentation_timeout" if isinstance(exc, _DeadlineExpired) else "augmentation_worker_failed"
                self._drop_worker()
                # Encode original first: an unencodable source must fail, not be
                # recorded as a usable fallback. Persist before returning it.
                original_arguments = dict(arguments, augment=False)
                augmentation.encode_record(**original_arguments)
                entry = self._persist_decision(arguments, reason, str(exc))
                return self._fallback(arguments, entry)
            except BaseException:
                self._drop_worker()
                raise

    def close(self) -> None:
        self._closed = True
        self._drop_worker()
        atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
