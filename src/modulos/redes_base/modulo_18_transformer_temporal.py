"""
Módulo 18: Rede Transformer Temporal
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import math


class RedeTransformerTemporal(nn.Module):
    """Transformer para séries temporais com atenção causal."""
    
    def __init__(self, dimensao: int = 64, num_heads: int = 4,
                 num_camadas: int = 3, dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dimensao = dimensao
        
        # Embedding posicional
        self.pos_encoder = PositionalEncoding(dimensao, dropout)
        
        # Encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dimensao,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_camadas)
        
        self.layer_norm = nn.LayerNorm(dimensao)
        
    def forward(self, x: torch.Tensor, mascara: torch.Tensor = None) -> torch.Tensor:
        x = self.pos_encoder(x)
        if mascara is None:
            mascara = self._gerar_mascara_causal(x.size(1), x.device)
        saida = self.transformer_encoder(x, mask=mascara)
        return self.layer_norm(saida)
    
    def _gerar_mascara_causal(self, tamanho: int, device: torch.device) -> torch.Tensor:
        mascara = torch.triu(torch.ones(tamanho, tamanho, device=device), diagonal=1)
        mascara = mascara.masked_fill(mascara == 1, float('-inf'))
        return mascara


class PositionalEncoding(nn.Module):
    """Encoding posicional sinusoidal."""
    
    def __init__(self, dimensao: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, dimensao)
        posicao = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dimensao, 2).float() * (-math.log(10000.0) / dimensao))
        pe[:, 0::2] = torch.sin(posicao * div_term)
        pe[:, 1::2] = torch.cos(posicao * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
