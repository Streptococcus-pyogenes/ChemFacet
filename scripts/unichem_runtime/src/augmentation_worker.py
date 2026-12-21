"""JSON-line RDKit service used only by IsolatedAugmentationClient."""

from __future__ import annotations

import ctypes
import json
import os
import signal
import sys


def _parent_death_signal() -> None:
    if not sys.platform.startswith("linux"):
        return
    expected = int(os.environ.get("UNICHEM_AUGMENT_PARENT_PID", os.getppid()))
    if os.getppid() != expected or expected == 1:
        os._exit(1)
    library = ctypes.CDLL(None, use_errno=True)
    if library.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    if os.getppid() != expected:
        os._exit(1)


def main() -> None:
    # Keep a private protocol FD. Any Python/native stdout diagnostics from
    # RDKit are redirected away from the JSON stream, including during import.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(message):
        protocol.write(json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n")
        protocol.flush()

    try:
        _parent_death_signal()
        from . import augmentation
        chemistry, rd_base, _ = augmentation._rdkit()
        rd_base.DisableLog("rdApp.*")
        augmentation._vocabulary()
        augmentation.encode_record(0, "CCO", 0)
        send({"type": "ready", "protocol": 1, "pid": os.getpid(),
              "augmentation_version": augmentation.AUGMENTATION_VERSION})
    except BaseException as exc:
        send({"type": "startup_error", "protocol": 1,
              "error_type": type(exc).__name__, "detail": str(exc)[:240]})
        raise SystemExit(2)

    for line in sys.stdin.buffer:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["request_id"]
            if request.get("type") != "encode":
                raise ValueError("Unknown augmentation protocol request")
            result = augmentation.encode_record(**request["record"])
        except Exception as exc:
            send({"type": "record_error", "request_id": request_id,
                  "error_type": type(exc).__name__, "detail": str(exc)[:240]})
        else:
            send({"type": "result", "request_id": request_id, "result": result})


if __name__ == "__main__":
    main()
