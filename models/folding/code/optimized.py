"""Measured execution path for the two-stream Fold trainer."""
import fast_loss
import fast_model
from fold_data import Corpus

OPTIONS = ("safe", "gate", "write", "direct", "loss", "unique")


def enable(model):
    before = [(name, id(p), p.requires_grad) for name, p in model.named_parameters()]
    fast_model.configure(model, OPTIONS)
    assert before == [(name, id(p), p.requires_grad) for name, p in model.named_parameters()]
    return model


class TrainingCorpus(Corpus):
    """Retain the original plan and validation reader, including epoch transitions."""
    def fetch(self, ep, step, rank):
        original = super().fetch(ep, step, rank)
        result = fast_model.unique_chains(original)
        result["match_plan"] = fast_loss.plan_matches(result)
        assert len(result["lm_ix"]) == len(original["seq"]) == sum(result["lengths"])
        return result
