"""
Módulo 17: Rede GRU
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class RedeGRU(nn.Module):
    """Rede GRU para processamento de sequências."""
    
    def __init__(self, dimensao_entrada: int = 64, dimensao_oculta: int = 128,
                 num_camadas: int = 2, bidirecional: bool = True, dropout: float = 0.2):
        super().__init__()
        self.dimensao_oculta = dimensao_oculta
        self.bidirecional = bidirecional
        
        self.gru = nn.GRU(
            input_size=dimensao_entrada,
            hidden_size=dimensao_oculta,
            num_layers=num_camadas,
            batch_first=True,
            bidirectional=bidirecional,
            dropout=dropout if num_camadas > 1 else 0
        )
        
        fator = 2 if bidirecional else 1
        self.layer_norm = nn.LayerNorm(dimensao_oculta * fator)
        self.dropout = nn.Dropout(dropout)
        self.projecao = nn.Linear(dimensao_oculta * fator, dimensao_oculta)
        
    def forward(self, x: torch.Tensor, retornar_sequencia: bool = True) -> torch.Tensor:
        saida_gru, h_n = self.gru(x)
        saida_gru = self.layer_norm(saida_gru)
        saida_gru = self.dropout(saida_gru)
        
        if retornar_sequencia:
            return self.projecao(saida_gru)
        else:
            if self.bidirecional:
                h_final = torch.cat([h_n[-2], h_n[-1]], dim=-1)
            else:
                h_final = h_n[-1]
            return self.projecao(h_final)
