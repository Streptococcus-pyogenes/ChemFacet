"""Packed bidirectional Transformer for masked protein backbone reconstruction."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

if __package__:
    from .molecular_masked_model import EncoderBlock, RMSNorm
else:
    from molecular_masked_model import EncoderBlock, RMSNorm


REGISTER_COUNT = 8
HIDDEN_SIZE = 768
HEAD_SIZE = 64


def _random_rotations(count, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    quaternions = torch.randn(count, 4, device=device, dtype=torch.float32, generator=generator)
    quaternions = quaternions * quaternions.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).rsqrt()
    w, x, y, z = quaternions.unbind(dim=-1)
    return torch.stack((
        1 - 2 * (y.square() + z.square()), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x.square() + z.square()), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x.square() + y.square()),
    ), dim=-1).reshape(count, 3, 3)


def make_coordinate_inputs(coords, atom_mask, cu_seqlens, register_indices, target_indices, rotation_seed):
    """Build packed coordinate features and masked targets from N, CA and C atoms.

    Coordinates and atom masks include the reserved register slots. Sequence offsets
    span these slots as well as residues. The seed controls one rotation per sequence
    and None leaves the already centered coordinates in their original orientation.
    """
    token_count = coords.shape[0]
    if coords.shape != (token_count, 3, 3) or atom_mask.shape != (token_count, 3):
        raise ValueError("Expected coordinates [tokens, 3, 3] and atom masks [tokens, 3]")

    with torch.autocast(device_type=coords.device.type, enabled=False):
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        structure_count = lengths.numel()
        structure = torch.repeat_interleave(
            torch.arange(structure_count, device=coords.device),
            lengths,
            output_size=token_count,
        )
        present = atom_mask.bool().index_fill(0, register_indices.reshape(-1), False)
        visible = present.index_fill(0, target_indices, False)
        coords = coords.float().masked_fill(~present.unsqueeze(-1), 0)

        visible_xyz = coords.masked_fill(~visible.unsqueeze(-1), 0)
        sums = coords.new_zeros((structure_count, 3)).index_add_(0, structure, visible_xyz.sum(dim=1))
        counts = coords.new_zeros(structure_count).index_add_(0, structure, visible.sum(dim=1).float())
        centers = sums / counts.clamp_min(1).unsqueeze(-1)
        centered = coords - centers.index_select(0, structure).unsqueeze(1)
        if rotation_seed is not None:
            rotations = _random_rotations(structure_count, coords.device, rotation_seed)
            rotation = rotations.index_select(0, structure).unsqueeze(1)
            # Pointwise products keep the rigid transform in FP32 even when TF32 matmul is enabled.
            centered = (
                centered[..., 0:1] * rotation[..., 0, :]
                + centered[..., 1:2] * rotation[..., 1, :]
                + centered[..., 2:3] * rotation[..., 2, :]
            )

        target_atom_mask = present.index_select(0, target_indices)
        target_xyz = centered.index_select(0, target_indices).masked_fill(~target_atom_mask.unsqueeze(-1), 0)
        input_xyz = centered.masked_fill(~visible.unsqueeze(-1), 0).reshape(token_count, 9)
        features = torch.cat((input_xyz, visible.float()), dim=-1)
    return features, target_xyz, target_atom_mask


class MolecularStructureModel(nn.Module):
    """Predict N, CA and C coordinates at masked positions of packed structures."""

    def __init__(self, max_context=32768, activation_checkpointing=False):
        super().__init__()
        self.max_context = max_context
        self.activation_checkpointing = activation_checkpointing
        self.input_proj = nn.Linear(12, HIDDEN_SIZE)
        self.register_tokens = nn.Parameter(torch.empty(REGISTER_COUNT, HIDDEN_SIZE))
        self.blocks = nn.ModuleList([
            EncoderBlock(HIDDEN_SIZE, 2048, 12, 4, HEAD_SIZE, 1e-5)
            for _ in range(12)
        ])
        self.norm = RMSNorm(HIDDEN_SIZE, 1e-5)
        self.coordinate_head = nn.Linear(HIDDEN_SIZE, 9)
        inverse_frequencies = 1.0 / (10000.0 ** (torch.arange(0, HEAD_SIZE, 2).float() / HEAD_SIZE))
        self.register_buffer("inv_freq", inverse_frequencies, persistent=False)

        nn.init.normal_(self.register_tokens, mean=0, std=0.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, features, positions, cu_seqlens, max_seqlen, register_indices, target_indices):
        if not 0 < max_seqlen <= self.max_context:
            raise ValueError(f"Sequence length {max_seqlen} exceeds native context {self.max_context}")

        structure_count = cu_seqlens.numel() - 1
        if register_indices.numel() != structure_count * REGISTER_COUNT:
            raise ValueError(f"Expected {REGISTER_COUNT} register slots per structure")

        with torch.autocast(device_type=features.device.type, enabled=False):
            angles = positions.float().unsqueeze(-1) * self.inv_freq.float().unsqueeze(0)
            angles = torch.cat((angles, angles), dim=-1)
            cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

        x = self.input_proj(features)
        registers = self.register_tokens.to(x.dtype).expand(structure_count, -1, -1).reshape(-1, HIDDEN_SIZE)
        x.index_copy_(0, register_indices.reshape(-1), registers)

        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(
                    block, x, cos, sin, cu_seqlens, max_seqlen,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                x = block(x, cos, sin, cu_seqlens, max_seqlen)
        selected = self.norm(x.index_select(0, target_indices))
        return self.coordinate_head(selected).reshape(-1, 3, 3)
