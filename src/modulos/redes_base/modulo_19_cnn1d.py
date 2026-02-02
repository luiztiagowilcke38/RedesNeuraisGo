"""
Módulo 19: Rede CNN 1D
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class RedeCNN1D(nn.Module):
    """Rede CNN 1D para detecção de padrões em séries temporais."""
    
    def __init__(self, dimensao_entrada: int = 64, canais: list = [64, 128, 256],
                 kernels: list = [3, 5, 7], dropout: float = 0.2):
        super().__init__()
        
        camadas = []
        in_channels = dimensao_entrada
        
        for i, (out_channels, kernel) in enumerate(zip(canais, kernels)):
            camadas.extend([
                nn.Conv1d(in_channels, out_channels, kernel, padding=kernel//2),
                nn.BatchNorm1d(out_channels),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels
            
        self.conv_layers = nn.Sequential(*camadas)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.projecao = nn.Linear(canais[-1], canais[-1])
        
    def forward(self, x: torch.Tensor, retornar_sequencia: bool = True) -> torch.Tensor:
        # x: (batch, seq, features) -> (batch, features, seq)
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        
        if retornar_sequencia:
            return x.transpose(1, 2)  # (batch, seq, features)
        else:
            x = self.global_pool(x).squeeze(-1)
            return self.projecao(x)


class ResidualCNN1D(nn.Module):
    """Bloco residual CNN 1D."""
    
    def __init__(self, canais: int, kernel: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(canais, canais, kernel, padding=kernel//2)
        self.bn1 = nn.BatchNorm1d(canais)
        self.conv2 = nn.Conv1d(canais, canais, kernel, padding=kernel//2)
        self.bn2 = nn.BatchNorm1d(canais)
        self.gelu = nn.GELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.gelu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.gelu(x + residual)
