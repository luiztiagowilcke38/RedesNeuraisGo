"""
Módulo 36: Ensemble Boosting Neural
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class ModeloFraco(nn.Module):
    """Modelo fraco para boosting."""
    def __init__(self, dim: int):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    def forward(self, x): 
        return self.rede(x)


class EnsembleBoosting(nn.Module):
    """Gradient Boosting com redes neurais."""
    
    def __init__(self, dim_entrada: int = 64, num_estimadores: int = 5, taxa_aprendizado: float = 0.1):
        super().__init__()
        self.taxa = taxa_aprendizado
        self.estimadores = nn.ModuleList([ModeloFraco(dim_entrada) for _ in range(num_estimadores)])
        self.pesos = nn.Parameter(torch.ones(num_estimadores) * taxa_aprendizado)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previsao = torch.zeros(x.shape[0], 1, device=x.device)
        for i, est in enumerate(self.estimadores):
            previsao = previsao + self.pesos[i] * est(x)
        return previsao


class AdaBoostNeural(nn.Module):
    """AdaBoost com redes neurais."""
    
    def __init__(self, dim_entrada: int = 64, num_estimadores: int = 5):
        super().__init__()
        self.estimadores = nn.ModuleList([
            nn.Sequential(nn.Linear(dim_entrada, 16), nn.ReLU(), nn.Linear(16, 1), nn.Tanh())
            for _ in range(num_estimadores)
        ])
        self.alphas = nn.Parameter(torch.ones(num_estimadores))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preds = torch.stack([est(x).squeeze() for est in self.estimadores], dim=1)
        return (preds * torch.softmax(self.alphas, dim=0)).sum(dim=1, keepdim=True)
