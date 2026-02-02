"""
Módulo 33: Neural ODE
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class FuncaoDinamica(nn.Module):
    """Define a dinâmica dx/dt = f(x, t)."""
    
    def __init__(self, dim: int, dim_oculta: int = 128):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim + 1, dim_oculta),  # +1 para tempo
            nn.Tanh(),
            nn.Linear(dim_oculta, dim_oculta),
            nn.Tanh(),
            nn.Linear(dim_oculta, dim)
        )
        
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_expandido = t.expand(x.shape[0], 1) if t.dim() == 0 else t.unsqueeze(-1)
        tx = torch.cat([t_expandido, x], dim=-1)
        return self.rede(tx)


class RedeNeuralODE(nn.Module):
    """Neural ODE usando integrador Euler simplificado."""
    
    def __init__(self, dim: int = 64, passos: int = 10):
        super().__init__()
        self.dinamica = FuncaoDinamica(dim)
        self.passos = passos
        
        self.encoder = nn.Linear(dim, dim)
        self.decoder = nn.Linear(dim, dim)
        
    def integrar_euler(self, x0: torch.Tensor, t_span: tuple) -> torch.Tensor:
        """Integração Euler simples."""
        t0, t1 = t_span
        dt = (t1 - t0) / self.passos
        
        x = x0
        t = torch.tensor(t0, device=x.device)
        
        trajetoria = [x]
        for _ in range(self.passos):
            dx = self.dinamica(t, x)
            x = x + dt * dx
            t = t + dt
            trajetoria.append(x)
            
        return torch.stack(trajetoria, dim=1)
    
    def forward(self, x: torch.Tensor, t_span: tuple = (0, 1)) -> torch.Tensor:
        x0 = self.encoder(x)
        trajetoria = self.integrar_euler(x0, t_span)
        x_final = trajetoria[:, -1]
        return self.decoder(x_final)
    
    def forward_sequencia(self, x: torch.Tensor, t_span: tuple = (0, 1)) -> torch.Tensor:
        """Retorna toda a trajetória."""
        x0 = self.encoder(x)
        trajetoria = self.integrar_euler(x0, t_span)
        return trajetoria
