"""
Módulo 31: Aprendizado Contrastivo
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RedeContrastiva(nn.Module):
    """Rede para aprendizado contrastivo (SimCLR-style)."""
    
    def __init__(self, dim_entrada: int = 64, dim_projecao: int = 32, temperatura: float = 0.5):
        super().__init__()
        self.temperatura = temperatura
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(dim_entrada, dim_entrada * 2),
            nn.GELU(),
            nn.Linear(dim_entrada * 2, dim_entrada),
            nn.GELU()
        )
        
        # Cabeça de projeção
        self.projecao = nn.Sequential(
            nn.Linear(dim_entrada, dim_entrada),
            nn.GELU(),
            nn.Linear(dim_entrada, dim_projecao)
        )
        
    def forward(self, x: torch.Tensor) -> tuple:
        h = self.encoder(x)
        z = self.projecao(h)
        z = F.normalize(z, dim=-1)
        return h, z
    
    def perda_contrastiva(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """InfoNCE loss."""
        batch_size = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)
        
        sim = torch.mm(z, z.T) / self.temperatura
        
        # Máscara para pares positivos
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels], dim=0)
        
        # Remove diagonal
        mascara = torch.eye(2 * batch_size, device=z.device).bool()
        sim.masked_fill_(mascara, float('-inf'))
        
        return F.cross_entropy(sim, labels)


class AugmentadorDados(nn.Module):
    """Augmentações para aprendizado contrastivo."""
    
    def __init__(self, ruido: float = 0.1, dropout: float = 0.1):
        super().__init__()
        self.ruido = ruido
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> tuple:
        x1 = x + torch.randn_like(x) * self.ruido
        x2 = self.dropout(x) + torch.randn_like(x) * self.ruido * 0.5
        return x1, x2
