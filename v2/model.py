"""
Neural Lindblad model.

Direct parameterization of (H, {V_k}). H enforced Hermitian via
H = (A + A†)/2 with A = H_real + i H_imag.
"""

from __future__ import annotations

import torch
import torch.nn as nn

DTYPE = torch.float64


class NeuralLindblad(nn.Module):
    def __init__(self, d: int, n_jump: int = 1, init_scale: float = 0.3,
                 device=None, dtype=DTYPE):
        super().__init__()
        self.d = d
        self.n_jump = n_jump
        kw = dict(dtype=dtype, device=device)
        self.H_real = nn.Parameter(torch.randn(d, d, **kw) * init_scale)
        self.H_imag = nn.Parameter(torch.randn(d, d, **kw) * init_scale)
        self.V_real = nn.ParameterList([
            nn.Parameter(torch.randn(d, d, **kw) * init_scale)
            for _ in range(n_jump)
        ])
        self.V_imag = nn.ParameterList([
            nn.Parameter(torch.randn(d, d, **kw) * init_scale)
            for _ in range(n_jump)
        ])

    def forward(self):
        d = self.d
        A = self.H_real + 1j * self.H_imag
        H = ((A + A.conj().T) / 2).to(torch.complex128)
        V_list = [
            (self.V_real[k] + 1j * self.V_imag[k]).to(torch.complex128)
            for k in range(self.n_jump)
        ]
        return H, V_list
