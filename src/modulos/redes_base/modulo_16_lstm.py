"""
Módulo 16: Rede LSTM
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class RedeLSTM(nn.Module):
    """Rede LSTM bidirecional para séries temporais."""
    
    def __init__(self, dimensao_entrada: int = 64, dimensao_oculta: int = 128,
                 num_camadas: int = 2, bidirecional: bool = True, dropout: float = 0.2):
        super().__init__()
        self.dimensao_oculta = dimensao_oculta
        self.num_camadas = num_camadas
        self.bidirecional = bidirecional
        
        self.lstm = nn.LSTM(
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
        
        # Projeção de saída
        self.projecao = nn.Linear(dimensao_oculta * fator, dimensao_oculta)
        
    def forward(self, x: torch.Tensor, retornar_sequencia: bool = True) -> torch.Tensor:
        saida_lstm, (h_n, c_n) = self.lstm(x)
        saida_lstm = self.layer_norm(saida_lstm)
        saida_lstm = self.dropout(saida_lstm)
        
        if retornar_sequencia:
            return self.projecao(saida_lstm)
        else:
            # Usa último estado
            if self.bidirecional:
                h_final = torch.cat([h_n[-2], h_n[-1]], dim=-1)
            else:
                h_final = h_n[-1]
            return self.projecao(h_final)
    
    def init_hidden(self, batch_size: int, device: torch.device):
        fator = 2 if self.bidirecional else 1
        h0 = torch.zeros(self.num_camadas * fator, batch_size, self.dimensao_oculta, device=device)
        c0 = torch.zeros(self.num_camadas * fator, batch_size, self.dimensao_oculta, device=device)
        return h0, c0
