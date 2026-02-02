"""
Módulo 27: Rede Multiescala
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
from .modulo_23_gcn import CamadaGCN


class RedeMultiescala(nn.Module):
    """Processa grafos em múltiplas escalas geográficas."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128,
                 escalas: list = [1, 2, 3], dropout: float = 0.1):
        super().__init__()
        self.escalas = escalas
        
        # GCN para cada escala
        self.gcns = nn.ModuleList([
            CamadaGCN(dim_entrada if i == 0 else dim_oculta, dim_oculta)
            for i, _ in enumerate(escalas)
        ])
        
        # Pooling para cada escala
        self.pools = nn.ModuleList([
            nn.Linear(dim_oculta, dim_oculta) for _ in escalas
        ])
        
        # Fusão de escalas
        self.fusao = nn.Sequential(
            nn.Linear(dim_oculta * len(escalas), dim_oculta),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_oculta, dim_oculta)
        )
        
        self.norm = nn.LayerNorm(dim_oculta)
        
    def _criar_adj_escala(self, adj: torch.Tensor, escala: int) -> torch.Tensor:
        """Cria adjacência para escala específica (potência da matriz)."""
        adj_escala = adj.clone()
        for _ in range(escala - 1):
            adj_escala = torch.matmul(adj_escala, adj)
        adj_escala = (adj_escala > 0).float()
        return adj_escala
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        saidas_escalas = []
        
        h = x
        for i, (escala, gcn, pool) in enumerate(zip(self.escalas, self.gcns, self.pools)):
            adj_escala = self._criar_adj_escala(adj, escala)
            h_escala = gcn(h if i == 0 else h_escala, adj_escala)
            h_escala = torch.relu(h_escala)
            saidas_escalas.append(pool(h_escala))
        
        # Concatena escalas
        multi = torch.cat(saidas_escalas, dim=-1)
        
        return self.norm(self.fusao(multi))
