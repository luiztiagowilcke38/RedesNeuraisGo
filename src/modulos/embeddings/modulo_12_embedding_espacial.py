"""
Módulo 12: Embedding Espacial
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import numpy as np


class EmbeddingEspacial(nn.Module):
    """Gera embeddings espaciais para coordenadas geográficas."""
    
    def __init__(self, dimensao: int = 64, num_frequencias: int = 16):
        super().__init__()
        self.dimensao = dimensao
        self.num_frequencias = num_frequencias
        
        # Frequências para encoding posicional
        self.frequencias = nn.Parameter(
            torch.linspace(0.1, 10, num_frequencias), requires_grad=False
        )
        
        # MLP para projeção
        dim_entrada = num_frequencias * 4  # sin/cos para lat e lon
        self.mlp = nn.Sequential(
            nn.Linear(dim_entrada, dimensao * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dimensao * 2, dimensao),
            nn.LayerNorm(dimensao)
        )
        
        # Embedding para regiões
        self.embed_regiao = nn.Embedding(5, dimensao // 2)  # 5 regiões do Brasil
        
        # Projeção final
        self.projecao_final = nn.Linear(dimensao + dimensao // 2, dimensao)
        
    def _codificar_coordenadas(self, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
        """Aplica encoding posicional às coordenadas."""
        lat_norm = lat / 90.0
        lon_norm = lon / 180.0
        
        lat_enc = torch.cat([
            torch.sin(lat_norm.unsqueeze(-1) * self.frequencias),
            torch.cos(lat_norm.unsqueeze(-1) * self.frequencias)
        ], dim=-1)
        
        lon_enc = torch.cat([
            torch.sin(lon_norm.unsqueeze(-1) * self.frequencias),
            torch.cos(lon_norm.unsqueeze(-1) * self.frequencias)
        ], dim=-1)
        
        return torch.cat([lat_enc, lon_enc], dim=-1)
    
    def forward(self, latitude: torch.Tensor, longitude: torch.Tensor,
                regiao: torch.Tensor = None) -> torch.Tensor:
        # Encoding de coordenadas
        coord_enc = self._codificar_coordenadas(latitude, longitude)
        embed_coord = self.mlp(coord_enc)
        
        if regiao is not None:
            embed_reg = self.embed_regiao(regiao)
            combinado = torch.cat([embed_coord, embed_reg], dim=-1)
            return self.projecao_final(combinado)
        
        return embed_coord
    
    def calcular_distancia(self, lat1: torch.Tensor, lon1: torch.Tensor,
                          lat2: torch.Tensor, lon2: torch.Tensor) -> torch.Tensor:
        """Calcula distância haversine entre pontos."""
        R = 6371  # Raio da Terra em km
        lat1_rad = torch.deg2rad(lat1)
        lat2_rad = torch.deg2rad(lat2)
        dlat = torch.deg2rad(lat2 - lat1)
        dlon = torch.deg2rad(lon2 - lon1)
        
        a = torch.sin(dlat/2)**2 + torch.cos(lat1_rad) * torch.cos(lat2_rad) * torch.sin(dlon/2)**2
        c = 2 * torch.atan2(torch.sqrt(a), torch.sqrt(1-a))
        
        return R * c
