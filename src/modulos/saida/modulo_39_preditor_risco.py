"""
Módulo 39: Preditor de Risco de Enchente
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreditorRisco(nn.Module):
    """Classifica o risco de enchente em categorias."""
    
    def __init__(self, dim_entrada: int = 64, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.classes_nomes = ['Baixo', 'Médio', 'Alto', 'Crítico']
        
        # Encoder de features
        self.encoder = nn.Sequential(
            nn.Linear(dim_entrada, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.GELU()
        )
        
        # Classificador
        self.classificador = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, num_classes)
        )
        
        # Regressor de probabilidade
        self.regressor_prob = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> dict:
        features = self.encoder(x)
        
        # Logits para classificação
        logits = self.classificador(features)
        probs = F.softmax(logits, dim=-1)
        classe = probs.argmax(dim=-1)
        
        # Probabilidade contínua
        prob_continua = self.regressor_prob(features)
        
        return {
            'logits': logits,
            'probabilidades': probs,
            'classe': classe,
            'probabilidade_enchente': prob_continua,
            'features': features
        }
    
    def classificar_risco(self, prob: float) -> str:
        """Converte probabilidade em categoria de risco."""
        if prob < 0.25:
            return 'Baixo'
        elif prob < 0.5:
            return 'Médio'
        elif prob < 0.75:
            return 'Alto'
        else:
            return 'Crítico'
    
    def perda(self, saida: dict, y_classe: torch.Tensor, 
              y_prob: torch.Tensor = None) -> torch.Tensor:
        perda_cls = F.cross_entropy(saida['logits'], y_classe)
        if y_prob is not None:
            perda_reg = F.mse_loss(saida['probabilidade_enchente'].squeeze(), y_prob)
            return perda_cls + 0.5 * perda_reg
        return perda_cls
