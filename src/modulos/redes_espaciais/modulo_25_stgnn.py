"""
Módulo 25: Rede Spatio-Temporal Graph Neural Network (ST-GNN)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
from .modulo_23_gcn import CamadaGCN


class RedeSTGNN(nn.Module):
    """Rede para processamento espaço-temporal em grafos."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128,
                 dim_saida: int = 64, num_camadas_temporais: int = 2):
        super().__init__()
        
        # Componente espacial
        self.gcn = CamadaGCN(dim_entrada, dim_oculta)
        
        # Componente temporal
        self.temporal = nn.GRU(dim_oculta, dim_oculta, num_camadas_temporais, batch_first=True)
        
        # Fusão espaço-temporal
        self.fusao = nn.Sequential(
            nn.Linear(dim_oculta * 2, dim_oculta),
            nn.GELU(),
            nn.Linear(dim_oculta, dim_saida)
        )
        
        self.norm = nn.LayerNorm(dim_saida)
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (batch, tempo, nos, features)
        batch, tempo, nos, feat = x.shape
        
        # Processa cada timestep espacialmente
        saidas_espaciais = []
        for t in range(tempo):
            h_espacial = self.gcn(x[:, t], adj)
            saidas_espaciais.append(h_espacial)
        
        espacial = torch.stack(saidas_espaciais, dim=1)  # (batch, tempo, nos, hidden)
        
        # Processa cada nó temporalmente
        saidas_temporais = []
        for n in range(nos):
            h_temporal, _ = self.temporal(espacial[:, :, n])
            saidas_temporais.append(h_temporal[:, -1])
        
        temporal = torch.stack(saidas_temporais, dim=1)  # (batch, nos, hidden)
        
        # Fusão
        ultimo_espacial = espacial[:, -1]  # (batch, nos, hidden)
        fusao_entrada = torch.cat([ultimo_espacial, temporal], dim=-1)
        
        return self.norm(self.fusao(fusao_entrada))
