"""
Módulo 30: Generative Adversarial Network (GAN)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class Gerador(nn.Module):
    """Gerador da GAN."""
    
    def __init__(self, dim_ruido: int = 32, dim_saida: int = 64, dim_oculta: int = 128):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim_ruido, dim_oculta),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(dim_oculta),
            nn.Linear(dim_oculta, dim_oculta * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(dim_oculta * 2),
            nn.Linear(dim_oculta * 2, dim_saida),
            nn.Tanh()
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.rede(z)


class Discriminador(nn.Module):
    """Discriminador da GAN."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim_entrada, dim_oculta * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(dim_oculta * 2, dim_oculta),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(dim_oculta, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x)


class RedeGAN(nn.Module):
    """GAN para augmentação de dados."""
    
    def __init__(self, dim_dados: int = 64, dim_ruido: int = 32):
        super().__init__()
        self.dim_ruido = dim_ruido
        self.gerador = Gerador(dim_ruido, dim_dados)
        self.discriminador = Discriminador(dim_dados)
        
    def gerar(self, num_amostras: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(num_amostras, self.dim_ruido, device=device)
        return self.gerador(z)
    
    def forward(self, x_real: torch.Tensor) -> dict:
        batch_size = x_real.shape[0]
        device = x_real.device
        
        # Gera dados falsos
        z = torch.randn(batch_size, self.dim_ruido, device=device)
        x_falso = self.gerador(z)
        
        # Discriminador
        d_real = self.discriminador(x_real)
        d_falso = self.discriminador(x_falso)
        
        return {'x_falso': x_falso, 'd_real': d_real, 'd_falso': d_falso}
