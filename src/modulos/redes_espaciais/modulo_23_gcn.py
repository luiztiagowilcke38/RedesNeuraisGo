"""
Módulo 23: Rede Graph Convolutional Network (GCN)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CamadaGCN(nn.Module):
    """Camada de convolução em grafos."""
    
    def __init__(self, dim_entrada: int, dim_saida: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(dim_entrada, dim_saida, bias=bias)
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # Normalização da matriz de adjacência
        grau = adj.sum(dim=-1, keepdim=True).clamp(min=1)
        adj_norm = adj / grau.sqrt() / grau.sqrt().transpose(-1, -2)
        
        # Propagação
        suporte = self.linear(x)
        saida = torch.matmul(adj_norm, suporte)
        return saida


class RedeGCN(nn.Module):
    """Graph Convolutional Network para análise espacial de municípios."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128,
                 dim_saida: int = 64, num_camadas: int = 3, dropout: float = 0.2):
        super().__init__()
        
        self.camadas = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        dims = [dim_entrada] + [dim_oculta] * (num_camadas - 1) + [dim_saida]
        
        for i in range(num_camadas):
            self.camadas.append(CamadaGCN(dims[i], dims[i+1]))
            self.norms.append(nn.LayerNorm(dims[i+1]))
            
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for i, (camada, norm) in enumerate(zip(self.camadas, self.norms)):
            x = camada(x, adj)
            x = norm(x)
            if i < len(self.camadas) - 1:
                x = F.gelu(x)
                x = self.dropout(x)
        return x
    
    @staticmethod
    def criar_matriz_adjacencia(coordenadas: torch.Tensor, k_vizinhos: int = 5) -> torch.Tensor:
        """Cria matriz de adjacência baseada em k-vizinhos mais próximos."""
        n = coordenadas.shape[0]
        dist = torch.cdist(coordenadas, coordenadas)
        _, indices = dist.topk(k_vizinhos + 1, largest=False)
        
        adj = torch.zeros(n, n, device=coordenadas.device)
        for i in range(n):
            adj[i, indices[i]] = 1
        adj = (adj + adj.T).clamp(max=1)
        return adj
