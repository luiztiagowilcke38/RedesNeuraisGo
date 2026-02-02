"""
Módulo 14: Embedding Topográfico
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class EmbeddingTopografico(nn.Module):
    """Gera embeddings para características topográficas."""
    
    def __init__(self, dimensao: int = 64, num_tipos_terreno: int = 5):
        super().__init__()
        self.dimensao = dimensao
        
        # Embedding para tipo de terreno
        self.embed_terreno = nn.Embedding(num_tipos_terreno, dimensao // 2)
        
        # Encoder para variáveis contínuas
        self.encoder_continuo = nn.Sequential(
            nn.Linear(5, dimensao),  # altitude, declividade, área, várzea, vulnerabilidade
            nn.ReLU(),
            nn.LayerNorm(dimensao),
            nn.Linear(dimensao, dimensao // 2)
        )
        
        # Fusão
        self.fusao = nn.Sequential(
            nn.Linear(dimensao, dimensao),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dimensao, dimensao)
        )
        
    def forward(self, altitude: torch.Tensor, declividade: torch.Tensor,
                area_varzea: torch.Tensor, vulnerabilidade: torch.Tensor,
                tipo_terreno: torch.Tensor) -> torch.Tensor:
        # Variáveis contínuas
        continuas = torch.stack([altitude, declividade, area_varzea, 
                                vulnerabilidade, altitude], dim=-1)
        embed_cont = self.encoder_continuo(continuas)
        
        # Tipo de terreno
        embed_terr = self.embed_terreno(tipo_terreno)
        
        # Fusão
        combinado = torch.cat([embed_cont, embed_terr], dim=-1)
        return self.fusao(combinado)
