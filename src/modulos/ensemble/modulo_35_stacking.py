"""
Módulo 35: Ensemble Stacking
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class EnsembleStacking(nn.Module):
    """Stacking de múltiplos modelos base."""
    
    def __init__(self, num_modelos: int = 5, dim_entrada: int = 64, dim_saida: int = 1):
        super().__init__()
        self.num_modelos = num_modelos
        
        # Meta-learner
        self.meta_learner = nn.Sequential(
            nn.Linear(num_modelos * dim_saida, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, dim_saida)
        )
        
        # Pesos aprendíveis para cada modelo
        self.pesos = nn.Parameter(torch.ones(num_modelos) / num_modelos)
        
    def forward(self, previsoes: list) -> torch.Tensor:
        """
        previsoes: lista de tensores (batch, dim_saida) de cada modelo
        """
        # Concatena previsões
        concat = torch.cat(previsoes, dim=-1)
        
        # Meta-learner
        saida_meta = self.meta_learner(concat)
        
        # Média ponderada como fallback
        pesos_norm = torch.softmax(self.pesos, dim=0)
        media_ponderada = sum(p * w for p, w in zip(previsoes, pesos_norm))
        
        # Combina meta-learner e média
        return 0.7 * saida_meta + 0.3 * media_ponderada
    
    def forward_somente_pesos(self, previsoes: list) -> torch.Tensor:
        """Usa apenas média ponderada."""
        pesos_norm = torch.softmax(self.pesos, dim=0)
        return sum(p * w for p, w in zip(previsoes, pesos_norm))
