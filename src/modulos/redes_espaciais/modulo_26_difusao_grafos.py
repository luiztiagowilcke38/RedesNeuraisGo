"""
Módulo 26: Rede de Difusão em Grafos
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class RedeDifusaoGrafos(nn.Module):
    """Modelo de difusão de informação em grafos."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128,
                 num_passos_difusao: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_passos = num_passos_difusao
        
        self.encoder = nn.Linear(dim_entrada, dim_oculta)
        
        self.difusao_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_oculta, dim_oculta),
                nn.LayerNorm(dim_oculta),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for _ in range(num_passos_difusao)
        ])
        
        self.decoder = nn.Linear(dim_oculta, dim_oculta)
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # Normaliza adjacência para difusão
        grau = adj.sum(dim=-1, keepdim=True).clamp(min=1)
        adj_norm = adj / grau
        
        h = self.encoder(x)
        
        for camada in self.difusao_layers:
            # Difusão: média ponderada dos vizinhos
            h_difundido = torch.matmul(adj_norm, h)
            h = camada(h_difundido) + h  # Residual
            
        return self.decoder(h)


class DifusaoAnisotropica(nn.Module):
    """Difusão com aprendizado de pesos direcionais."""
    
    def __init__(self, dim: int, num_passos: int = 3):
        super().__init__()
        self.pesos = nn.ParameterList([
            nn.Parameter(torch.ones(1)) for _ in range(num_passos)
        ])
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for peso in self.pesos:
            x = (1 - peso) * x + peso * torch.matmul(adj, x)
        return self.mlp(x)
