"""Resume at the current epoch-13 floor. Schedule the second ramp by committed updates."""
from dataclasses import asdict, dataclass, replace
from adaptive_lr import Config as OriginalConfig, Policy as OriginalPolicy


@dataclass(frozen=True)
class Config(OriginalConfig):
    patience: int = 10
    restart_at: int = 104435
    restart_warmup: int = 5000
    restart_peak: float = 3e-6


def check_signature(saved, expected, cfg, done):
    # A pre-change checkpoint is allowed only for epoch 13, with exactly the old recipe.
    # This also covers a global best saved before the schedule change.
    if saved == expected:
        return
    previous = dict(expected, lr_control=asdict(OriginalConfig(cfg.total)))
    if not (0 <= done < cfg.restart_at and saved == previous):
        raise ValueError('Checkpoint configuration mismatch')


class Policy(OriginalPolicy):
    def lr(self, cfg, done):
        if not 0 <= done < cfg.total:
            raise ValueError(done)
        if done < cfg.restart_at:
            # A late rollback can restore the best model from epoch 13.
            if self.anchor >= cfg.restart_at:
                return cfg.floor
            return super().lr(cfg, done)
        if self.anchor >= cfg.restart_at:
            # A reduction or recovery made during epoch 14 takes precedence.
            return super().lr(cfg, done)
        local = replace(cfg, total=cfg.total-cfg.restart_at, warmup=cfg.restart_warmup,
                        start=cfg.floor, peak=cfg.restart_peak)
        return OriginalPolicy.lr(replace(self, anchor=-1), local, done-cfg.restart_at)

    def observe(self, cfg, done, rmsd):
        if cfg.restart_at <= done <= cfg.restart_at+cfg.restart_warmup:
            # Reset the plateau window at the boundary and keep checking for divergence.
            cfg = replace(cfg, warmup=cfg.restart_at+cfg.restart_warmup)
        return super().observe(cfg, done, rmsd)

    def rollback(self, cfg, failed_at, restore_step, lr):
        super().rollback(cfg, failed_at, restore_step, lr)
        if failed_at > cfg.restart_at:
            # Replaying epoch 13 must not repeat a failed epoch-14 warmup.
            self.anchor = max(self.anchor, cfg.restart_at)
