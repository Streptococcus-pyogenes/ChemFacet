"""Verify a ChemFacet export and strictly load one model on CPU. No forward pass."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import sys
from threading import RLock


MANIFEST = Path(__file__).resolve().with_name("manifest.json")
SCRIPTS = MANIFEST.parents[1] / "scripts"
_LOCK = RLock()
_ENCODERS = {"smiles-mlm.safetensors", "protein-mlm.safetensors", "structure.safetensors"}


def verify(path):
    """Check the exported filename, byte count and SHA-256 using only Python."""
    path = Path(path)
    if path.name not in _ENCODERS:
        raise ValueError(f"Choose one of {sorted(_ENCODERS)}.")
    matches = [r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))
               if r["file"] == path.name]
    if path.suffix != ".safetensors" or len(matches) != 1:
        raise ValueError(f"Expected one manifest entry for {path.name}. Keep the release filename.")
    record = matches[0]
    if path.stat().st_size != record["size"]:
        raise ValueError(f"Incorrect file size for {path.name}. Check the download.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}.")
    return record


@contextmanager
def _source_modules(names, directory=None):
    # The original modules use bare sibling imports. Keep their names local to
    # construction and refuse collisions with other packages in the caller.
    directory = (directory or SCRIPTS).resolve()
    if not (directory / (names[0] + ".py")).is_file():
        raise FileNotFoundError(f"Missing model source in {directory}. Use the full repository.")
    with _LOCK:
        existing = {name for name in names if name in sys.modules}
        for name in existing:
            filename = getattr(sys.modules[name], "__file__", None)
            if not filename or not Path(filename).resolve().is_relative_to(directory):
                raise ImportError(f"Conflicting module {name!r}. Run this loader in a fresh process.")
        sys.path.insert(0, str(directory))
        try:
            yield importlib.import_module(names[0])
        finally:
            sys.path.remove(str(directory))
            for name in names:
                if name not in existing:
                    sys.modules.pop(name, None)


def _build(record):
    cfg = dict(record["configuration"])
    structure = record["file"] == "structure.safetensors"
    if record["state_key"] != ("model" if structure else "model_state_dict"):
        raise ValueError("Unexpected encoder state key.")
    if structure:
        with _source_modules(("molecular_structure_model", "molecular_masked_model")) as source:
            if cfg.pop("register_tokens") != source.REGISTER_COUNT:
                raise ValueError("Structure register count does not match this model.")
            return source.MolecularStructureModel(**cfg)
    with _source_modules(("molecular_masked_model",)) as source:
        return source.MolecularMaskedLM(**cfg, activation_checkpointing=False)


def load_model(path):
    """Return the original PyTorch module in eval mode with all state keys checked."""
    record = verify(path)
    try:
        import torch
        from safetensors.torch import load_file
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            model = _build(record)
    except (ImportError, OSError) as exc:
        raise ImportError(
            f"{exc}\nStrict loading needs PyTorch and safetensors. Original model imports "
            "also need FlashAttention. "
            "Use --verify-only for a checksum check without these dependencies."
        ) from exc
    state = load_file(str(path), device="cpu")
    if len(state) != record["entries"]:
        raise ValueError(f"Expected {record['entries']} tensors, found {len(state)}.")
    model.load_state_dict(state, strict=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="A release .safetensors file with its original name")
    parser.add_argument("--verify-only", action="store_true", help="Only check file size and SHA-256")
    args = parser.parse_args()
    try:
        if args.verify_only:
            print(f"{args.path.name}  {verify(args.path)['sha256']}")
        else:
            model = load_model(args.path)
            print(f"Loaded {type(model).__name__} on CPU ({len(model.state_dict())} tensors).")
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
