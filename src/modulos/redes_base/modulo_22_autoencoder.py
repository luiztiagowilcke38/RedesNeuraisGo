"""
Módulo 22: Rede Autoencoder
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class RedeAutoencoder(nn.Module):
    """Autoencoder para representação latente."""
    
    def __init__(self, dimensao_entrada: int = 64, dimensao_latente: int = 32,
                 camadas_encoder: list = [128, 64]):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        dim = dimensao_entrada
        for hidden_dim in camadas_encoder:
            encoder_layers.extend([
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            ])
            dim = hidden_dim
        encoder_layers.append(nn.Linear(dim, dimensao_latente))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        dim = dimensao_latente
        for hidden_dim in reversed(camadas_encoder):
            decoder_layers.extend([
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            ])
            dim = hidden_dim
        decoder_layers.append(nn.Linear(dim, dimensao_entrada))
        self.decoder = nn.Sequential(*decoder_layers)
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> tuple:
        z = self.encode(x)
        x_rec = self.decode(z)
        return x_rec, z


class DenoisingAutoencoder(RedeAutoencoder):
    """Autoencoder de denoising."""
    
    def __init__(self, dimensao_entrada: int = 64, dimensao_latente: int = 32,
                 nivel_ruido: float = 0.1):
        super().__init__(dimensao_entrada, dimensao_latente)
        self.nivel_ruido = nivel_ruido
        
    def adicionar_ruido(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            ruido = torch.randn_like(x) * self.nivel_ruido
            return x + ruido
        return x
    
    def forward(self, x: torch.Tensor) -> tuple:
        x_ruido = self.adicionar_ruido(x)
        z = self.encode(x_ruido)
        x_rec = self.decode(z)
        return x_rec, z
