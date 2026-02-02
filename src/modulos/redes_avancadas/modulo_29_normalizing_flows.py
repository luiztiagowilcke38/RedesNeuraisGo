"""
Módulo 29: Normalizing Flows
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CamadaPlanar(nn.Module):
    """Camada de fluxo planar."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.u = nn.Parameter(torch.randn(dim) * 0.01)
        self.w = nn.Parameter(torch.randn(dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(1))
        
    def forward(self, z: torch.Tensor) -> tuple:
        linear = (z @ self.w + self.b).unsqueeze(-1)
        f_z = z + self.u * torch.tanh(linear)
        
        # Log determinante do Jacobiano
        psi = (1 - torch.tanh(linear) ** 2) * self.w
        log_det = torch.log(torch.abs(1 + psi @ self.u) + 1e-8)
        
        return f_z, log_det.squeeze()


class RedeNormalizingFlows(nn.Module):
    """Normalizing Flows para modelagem de distribuições complexas."""
    
    def __init__(self, dim: int = 64, num_fluxos: int = 8):
        super().__init__()
        self.fluxos = nn.ModuleList([CamadaPlanar(dim) for _ in range(num_fluxos)])
        self.dim = dim
        
    def forward(self, z: torch.Tensor) -> tuple:
        log_det_total = 0
        for fluxo in self.fluxos:
            z, log_det = fluxo(z)
            log_det_total = log_det_total + log_det
        return z, log_det_total
    
    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        z_k, log_det = self.forward(z)
        log_p_z0 = -0.5 * (z.shape[-1] * torch.log(torch.tensor(2 * 3.14159)) + (z**2).sum(-1))
        return log_p_z0 + log_det
    
    def amostrar(self, num_amostras: int, device: torch.device) -> torch.Tensor:
        z0 = torch.randn(num_amostras, self.dim, device=device)
        zk, _ = self.forward(z0)
        return zk
