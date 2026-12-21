"""Adaptive LR policy. Inputs are completed optimizer steps, not microbatches."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Config:
    total: int
    warmup: int = 5000
    start: float = 6e-7
    peak: float = 3e-5
    floor: float = 6e-7
    interval: int = 1000
    patience: int = 3
    rel_threshold: float = 1e-4
    plateau_factor: float = .5
    divergence: float = .05
    severe_checks: int = 2
    rollback_factor: float = .3
    max_failed_replays: int = 3

@dataclass
class Policy:
    best: float
    best_step: int = 0
    reference: float = 0.
    stale: int = 0
    severe: int = 0
    anchor: int = -1
    anchor_lr: float = 0.
    reductions: int = 0
    rollbacks: int = 0
    replay_until: int = 0
    failed_replays: int = 0

    def __post_init__(self):
        if self.reference == 0.:
            self.reference = self.best
        if not math.isfinite(self.best) or self.best <= 0:
            raise ValueError('Baseline must be finite and positive')

    def lr(self, cfg, done):
        if not 0 <= done < cfg.total:
            raise ValueError(done)
        if self.anchor < 0 and done < cfg.warmup:
            if done == cfg.warmup - 1:
                return cfg.peak
            return cfg.start + (cfg.peak-cfg.start)*done/(cfg.warmup-1)
        anchor, peak = (cfg.warmup-1, cfg.peak) if self.anchor < 0 else (self.anchor, self.anchor_lr)
        if done < anchor:
            raise ValueError('Cursor predates LR schedule')
        if done == cfg.total - 1:
            return cfg.floor
        ratio = (done-anchor)/(cfg.total-1-anchor)
        return cfg.floor + .5*(peak-cfg.floor)*(1.+math.cos(math.pi*ratio))

    def observe(self, cfg, done, rmsd):
        """Return action and improvement. Call after every validation, including boundaries."""
        if not math.isfinite(rmsd):
            return 'nonfinite', False
        if done > self.replay_until:
            self.failed_replays = 0
        better = rmsd < self.best
        if better:
            self.best, self.best_step = rmsd, done
        severe = rmsd >= self.best*(1.+cfg.divergence)
        if not severe:
            self.severe = 0
        if done <= cfg.warmup or rmsd < self.reference*(1.-cfg.rel_threshold):
            self.stale, self.reference = 0, self.best
        elif done % cfg.interval == 0:
            self.stale += 1
        if severe and (done % cfg.interval == 0 or done == cfg.total):
            self.severe += 1
        if self.severe >= cfg.severe_checks:
            return 'diverged', False
        if self.stale >= cfg.patience and done < cfg.total:
            self.stale = 0
            current = self.lr(cfg, done-1)
            if current > cfg.floor:
                self.anchor, self.anchor_lr = done, max(cfg.floor, current*cfg.plateau_factor)
                self.reductions += 1
                return 'plateau', better
        return 'keep', better

    def rollback(self, cfg, failed_at, restore_step, lr):
        """Restore a known-good cursor, retaining reduction history, without another warmup."""
        if not 0 <= restore_step < failed_at <= cfg.total or restore_step < self.best_step:
            raise ValueError('Invalid recovery point')
        self.failed_replays = (self.failed_replays+1 if failed_at <= self.replay_until else 1)
        if self.failed_replays > cfg.max_failed_replays:
            raise RuntimeError('Repeated recovery failed. Retaining the last healthy checkpoint.')
        self.replay_until = max(failed_at, self.replay_until)
        self.anchor, self.anchor_lr = restore_step, max(cfg.floor, lr*cfg.rollback_factor)
        self.rollbacks += 1
        self.stale = self.severe = 0
        self.reference = self.best
