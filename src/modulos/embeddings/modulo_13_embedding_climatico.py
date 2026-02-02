"""
Módulo 13: Embedding Climático
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class EmbeddingClimatico(nn.Module):
    """Gera embeddings para variáveis climáticas."""
    
    def __init__(self, dimensao: int = 64, num_variaveis: int = 6):
        super().__init__()
        self.dimensao = dimensao
        
        # Encoder para cada variável climática
        self.encoder = nn.Sequential(
            nn.Linear(num_variaveis, dimensao),
            nn.ReLU(),
            nn.LayerNorm(dimensao),
            nn.Linear(dimensao, dimensao),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Atenção para ponderar variáveis
        self.atencao = nn.Sequential(
            nn.Linear(dimensao, dimensao // 2),
            nn.Tanh(),
            nn.Linear(dimensao // 2, 1)
        )
        
        # Projeção final
        self.projecao = nn.Linear(dimensao, dimensao)
        
    def forward(self, temperatura: torch.Tensor, umidade: torch.Tensor,
                pressao: torch.Tensor, vento_vel: torch.Tensor,
                precipitacao: torch.Tensor, indice: torch.Tensor) -> torch.Tensor:
        # Empilha variáveis
        x = torch.stack([temperatura, umidade, pressao, 
                        vento_vel, precipitacao, indice], dim=-1)
        
        # Encoding
        encoded = self.encoder(x)
        
        # Atenção
        pesos = torch.softmax(self.atencao(encoded), dim=-2)
        ponderado = encoded * pesos
        
        return self.projecao(ponderado)
