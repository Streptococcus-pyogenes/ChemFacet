"""Use the same canonical inputs and feature/weight alignment as the released models."""
from collections import OrderedDict
import hashlib
import math
from pathlib import Path
import re
from time import perf_counter


DOMAINS = {"smiles": 6766, "protein": 2243}
SEED = 20261210
MODEL = "Pure Random Top-K · Linear"


class InputError(ValueError):
    """Safe, localized input validation errors for the browser."""

    def __init__(self, ko, en):
        super().__init__(en)
        self.ko = ko

    def message(self, language):
        return self.ko if language == "ko" else str(self)


def clean_input(domain, text):
    if not isinstance(domain, str) or domain not in DOMAINS:
        raise InputError("저분자 또는 단백질 서열을 선택해 주세요.", "Select SMILES or protein sequence.")
    if not isinstance(text, str) or not text.strip():
        raise InputError("분석할 내용을 입력해 주세요.", "Enter a SMILES string or protein sequence.")
    text = text.strip()
    if domain == "protein":
        lines = text.splitlines()
        if lines[0].startswith(">"):
            lines = lines[1:]
        if any(line.lstrip().startswith(">") for line in lines):
            raise InputError("FASTA 서열은 하나씩 입력해 주세요.", "Enter one FASTA record.")
        seq = "".join("".join(lines).split())
        if not re.fullmatch("[A-Za-z]+", seq):
            raise InputError("아미노산 한 글자 기호 또는 FASTA 서열을 입력해 주세요.",
                             "Use single-letter amino acid codes or a FASTA record.")
        return seq.upper()

    if len(text) > 8192:
        raise InputError("SMILES 입력은 최대 8,192자입니다.", "SMILES input is limited to 8,192 characters.")
    invalid = InputError("올바른 SMILES 한 개를 입력해 주세요.", "Enter one valid SMILES string.")
    if not text.isascii() or any(ch.isspace() or not ch.isprintable() for ch in text):
        raise invalid
    from rdkit import Chem, rdBase
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        try:
            molecule = Chem.MolFromSmiles(text, params)
            if molecule is None or not molecule.GetNumAtoms():
                raise invalid
            if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
                raise InputError("와일드카드 원자(*)는 예측을 지원하지 않습니다.",
                                 "Wildcard atoms (*) are unsupported for prediction.")
            # Preserve disconnected components, isotopes, stereochemistry and charge.
            return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        except InputError:
            raise
        except (RuntimeError, ValueError, OverflowError) as exc:
            raise invalid from exc


class Engine:
    """One worker owns both models. Never persist submitted inputs or scores."""

    def __init__(self, weights, cache, threads):
        self.weights = Path(weights).resolve()
        self.cache = Path(cache).resolve()
        self.threads = threads
        self.models = {}
        self.recent = OrderedDict()
        self.configured = False

    def load(self, domain):
        if domain not in self.models:
            if not self.configured:
                import torch
                torch.set_num_threads(self.threads)
                self.configured = True
            from .encoder import Encoder
            from .heads import Heads
            network = Encoder(domain, self.weights)
            heads = Heads(domain, self.weights, self.cache)
            if len(heads.metrics) != 14 or any(len(c) != DOMAINS[domain] for c in heads.metrics):
                raise RuntimeError("Evaluation data do not match the application catalog.")
            self.models[domain] = network, heads
        return self.models[domain]

    def predict(self, domain, text):
        started = perf_counter()
        canonical = clean_input(domain, text)
        key = (domain, hashlib.sha256(canonical.encode("ascii")).digest())
        encoder, heads = self.load(domain)
        cached = key in self.recent
        if cached:
            self.recent.move_to_end(key)
            values = self.recent[key]
        else:
            try:
                ids, activations = encoder.encode(canonical)
            except ValueError as exc:
                if "511" in str(exc):
                    raise InputError("정규화한 SMILES가 모델의 입력 한도인 511토큰을 넘습니다.",
                                     "Canonical SMILES exceeds the 511-token limit.") from exc
                if domain == "smiles":
                    raise InputError("모델이 처리할 수 없는 SMILES 표기가 포함되어 있습니다.",
                                     "The model cannot tokenize this SMILES string.") from exc
                raise InputError("서열을 처리할 수 없습니다. 아미노산 기호를 확인해 주세요.",
                                 "Cannot encode this sequence. Check the amino acid symbols.") from exc
            values = [float(x) for x in heads.predict(ids, activations)]
            if len(values) != DOMAINS[domain] or not all(map(math.isfinite, values)):
                raise RuntimeError("Invalid or incomplete linear output.")
            self.recent[key] = values
            if len(self.recent) > 12:
                self.recent.popitem(last=False)
        return dict(domain=domain, values=values, metrics=heads.metrics, model=MODEL,
                    seed=SEED, cached=cached, elapsed_ms=round((perf_counter()-started)*1000, 1))
