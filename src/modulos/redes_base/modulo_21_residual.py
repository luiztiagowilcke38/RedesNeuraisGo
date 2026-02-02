"""
Módulo 21: Rede Residual
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class BlocoResidual(nn.Module):
    """Bloco residual básico."""
    
    def __init__(self, dimensao: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(dimensao, dimensao * 2)
        self.linear2 = nn.Linear(dimensao * 2, dimensao)
        self.norm1 = nn.LayerNorm(dimensao)
        self.norm2 = nn.LayerNorm(dimensao)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.gelu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return self.norm2(x + residual)


class RedeResidual(nn.Module):
    """Rede com múltiplos blocos residuais."""
    
    def __init__(self, dimensao_entrada: int = 64, dimensao_oculta: int = 128,
                 num_blocos: int = 4, dropout: float = 0.1):
        super().__init__()
        
        self.entrada = nn.Linear(dimensao_entrada, dimensao_oculta)
        self.blocos = nn.ModuleList([
            BlocoResidual(dimensao_oculta, dropout) for _ in range(num_blocos)
        ])
        self.saida = nn.Linear(dimensao_oculta, dimensao_oculta)
        self.norm_final = nn.LayerNorm(dimensao_oculta)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.entrada(x)
        for bloco in self.blocos:
            x = bloco(x)
        x = self.norm_final(x)
        return self.saida(x)


class DenseBlock(nn.Module):
    """Bloco denso inspirado em DenseNet."""
    
    def __init__(self, dimensao: int, taxa_crescimento: int = 32, num_camadas: int = 4):
        super().__init__()
        self.camadas = nn.ModuleList()
        dim_atual = dimensao
        
        for _ in range(num_camadas):
            self.camadas.append(nn.Sequential(
                nn.LayerNorm(dim_atual),
                nn.Linear(dim_atual, taxa_crescimento),
                nn.GELU()
            ))
            dim_atual += taxa_crescimento
            
        self.projecao = nn.Linear(dim_atual, dimensao)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for camada in self.camadas:
            concat = torch.cat(features, dim=-1)
            features.append(camada(concat))
        return self.projecao(torch.cat(features, dim=-1))
