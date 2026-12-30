"""Source-only spatial objective in the original frozen physical units.

Protocol24c4406 and pre-implementation alpha-unit clarification4dd211a.
Original complete GeomLoss distributions and scalar BCE are reused.
"""
from __future__ import annotations

import torch
from torch import nn

import field_loss
from g_dataset import reference

PROTOCOL = '24c4406448ee4f23d32ff64807668e1c57e5bb8c'
ALPHA_PROTOCOL = '4dd211ac7ec9c6bf9df7ead4a30def39329f57cd'
SCALE_SHA = 'e8b757a9035a6c5ca4435ce42c726f1018cb9d0e233721b6ca21d412c389124a'


def physical_alpha_diagnostics(diagnostics, bounds):
    """Original BCE consumes physical alpha logits, not range-unit logits."""
    if float(bounds[0, 6]) == 0. and float(bounds[1, 6]) == 1.:
        return diagnostics
    alpha = diagnostics['linear_scalars'][..., 6].clamp(2.**-23, 1. - 2.**-23)
    logits = diagnostics['scalar_logits'].clone()
    logits[..., 6] = torch.log(alpha) - torch.log1p(-alpha)
    return dict(diagnostics, scalar_logits=logits)


class SpatialSourceLoss(nn.Module):
    def __init__(self, scale_manifest):
        super().__init__()
        self.original = field_loss.FieldSourceLoss(scale_manifest)
        if self.original.scale_reference['sha256'] != SCALE_SHA:
            raise ValueError('Spatial source loss requires the verified denominator units v2')

    def source_identity(self):
        return {'protocol_commit': PROTOCOL, 'alpha_unit_commit': ALPHA_PROTOCOL,
                'code': reference(__file__), 'original': self.original.source_identity(),
                'aligned': 'mean(square((physical10(candidate)-physical10(source))/scale10))',
                'aligned_weight': 1., 'patch_and_alpha_weight': 1.,
                'alpha_units': 'Physical Aux probability, original stable unit logits only for exact [0,1] range'}

    def forward(self, candidate, target, semantics, owner, rng, diagnostics, constant_mask9, bounds):
        physical_diag = physical_alpha_diagnostics(diagnostics, bounds)
        distribution, terms = self.original(candidate, target, semantics, owner, rng,
                                             physical_diag, constant_mask9)
        scale = candidate.new_tensor(self.original.owners[str(owner)]['scale10'])[None, :, None, None]
        aligned = ((field_loss.physical10(candidate) - field_loss.physical10(target)) / scale).square().mean()
        terms = dict(terms, aligned_physical_mse=aligned)
        return distribution + aligned, terms
