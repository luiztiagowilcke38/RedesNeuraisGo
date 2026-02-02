"""
Módulo 24: Rede Graph Attention Network (GAT)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CamadaGAT(nn.Module):
    """Camada de atenção em grafos."""
    
    def __init__(self, dim_entrada: int, dim_saida: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.dim_head = dim_saida // num_heads
        
        self.W = nn.Linear(dim_entrada, dim_saida, bias=False)
        self.a = nn.Parameter(torch.randn(num_heads, 2 * self.dim_head))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        N = x.shape[-2]
        h = self.W(x).view(*x.shape[:-1], self.num_heads, self.dim_head)
        
        # Calcula coeficientes de atenção
        hi = h.unsqueeze(-3).expand(*h.shape[:-2], N, self.num_heads, self.dim_head)
        hj = h.unsqueeze(-4).expand(*h.shape[:-2], N, self.num_heads, self.dim_head)
        
        concat = torch.cat([hi, hj], dim=-1)
        e = (concat * self.a).sum(dim=-1)
        e = self.leaky_relu(e)
        
        # Mascara com adjacência
        mascara = adj.unsqueeze(-1).expand_as(e)
        e = e.masked_fill(mascara == 0, float('-inf'))
        
        alpha = F.softmax(e, dim=-2)
        alpha = self.dropout(alpha)
        
        # Agregação
        h_prime = (alpha.unsqueeze(-1) * hj).sum(dim=-3)
        return h_prime.view(*x.shape[:-1], -1)


class RedeGAT(nn.Module):
    """Graph Attention Network."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128,
                 dim_saida: int = 64, num_camadas: int = 2, num_heads: int = 4):
        super().__init__()
        
        self.camadas = nn.ModuleList([
            CamadaGAT(dim_entrada if i == 0 else dim_oculta, dim_oculta if i < num_camadas-1 else dim_saida, num_heads)
            for i in range(num_camadas)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim_oculta if i < num_camadas-1 else dim_saida) for i in range(num_camadas)])
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for i, (camada, norm) in enumerate(zip(self.camadas, self.norms)):
            x = camada(x, adj)
            x = norm(x)
            if i < len(self.camadas) - 1:
                x = F.elu(x)
        return x
