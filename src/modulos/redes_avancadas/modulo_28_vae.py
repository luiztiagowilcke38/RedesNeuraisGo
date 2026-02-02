"""
Módulo 28: Variational Autoencoder (VAE)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RedeVAE(nn.Module):
    """Variational Autoencoder para quantificação de incerteza."""
    
    def __init__(self, dim_entrada: int = 64, dim_latente: int = 32, dim_oculta: int = 128):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(dim_entrada, dim_oculta),
            nn.GELU(),
            nn.Linear(dim_oculta, dim_oculta),
            nn.GELU()
        )
        
        self.fc_mu = nn.Linear(dim_oculta, dim_latente)
        self.fc_logvar = nn.Linear(dim_oculta, dim_latente)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(dim_latente, dim_oculta),
            nn.GELU(),
            nn.Linear(dim_oculta, dim_oculta),
            nn.GELU(),
            nn.Linear(dim_oculta, dim_entrada)
        )
        
    def encode(self, x: torch.Tensor) -> tuple:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparametrize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> tuple:
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        return self.decode(z), mu, logvar, z
    
    def perda_vae(self, x_rec: torch.Tensor, x: torch.Tensor, 
                  mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        rec_loss = F.mse_loss(x_rec, x, reduction='mean')
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return rec_loss + beta * kl_loss
    
    def amostrar(self, num_amostras: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(num_amostras, self.fc_mu.out_features, device=device)
        return self.decode(z)
