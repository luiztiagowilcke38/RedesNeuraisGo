"""
Módulo 34: Physics-Informed Neural Network (PINN)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class RedePINN(nn.Module):
    """PINN incorporando equações hidrológicas simplificadas."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128, dim_saida: int = 1):
        super().__init__()
        
        self.rede = nn.Sequential(
            nn.Linear(dim_entrada, dim_oculta),
            nn.Tanh(),
            nn.Linear(dim_oculta, dim_oculta),
            nn.Tanh(),
            nn.Linear(dim_oculta, dim_oculta),
            nn.Tanh(),
            nn.Linear(dim_oculta, dim_saida)
        )
        
        # Parâmetros físicos aprendíveis
        self.coef_escoamento = nn.Parameter(torch.tensor(0.3))
        self.coef_infiltracao = nn.Parameter(torch.tensor(0.5))
        self.tempo_concentracao = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x)
    
    def residuo_fisico(self, precipitacao: torch.Tensor, nivel_rio: torch.Tensor,
                       dt: float = 1.0) -> torch.Tensor:
        """Calcula resíduo da equação de balanço hídrico."""
        # dN/dt = C_e * P - C_i * N - Q
        # Onde N = nível, P = precipitação, Q = vazão
        
        # Estima derivada temporal
        dN_dt = torch.gradient(nivel_rio, spacing=(dt,), dim=-1)[0] if nivel_rio.dim() > 1 else nivel_rio
        
        # Balanço hídrico simplificado
        entrada = self.coef_escoamento * precipitacao
        saida = self.coef_infiltracao * nivel_rio
        
        residuo = dN_dt - entrada + saida
        return residuo
    
    def perda_pinn(self, x: torch.Tensor, y_true: torch.Tensor,
                   precipitacao: torch.Tensor, peso_fisico: float = 0.1) -> torch.Tensor:
        """Perda combinando dados e física."""
        y_pred = self.forward(x)
        
        # Perda de dados
        perda_dados = nn.functional.mse_loss(y_pred, y_true)
        
        # Perda física
        residuo = self.residuo_fisico(precipitacao, y_pred.squeeze())
        perda_fisica = (residuo ** 2).mean()
        
        return perda_dados + peso_fisico * perda_fisica


class EquacaoManningPINN(nn.Module):
    """PINN baseado na equação de Manning."""
    
    def __init__(self, dim_entrada: int = 6):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim_entrada, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.n_manning = nn.Parameter(torch.tensor(0.035))
        
    def forward(self, area: torch.Tensor, raio_h: torch.Tensor, 
                decliv: torch.Tensor) -> torch.Tensor:
        """Prevê vazão usando Manning."""
        vazao_manning = (1/self.n_manning) * area * (raio_h ** (2/3)) * (decliv ** 0.5)
        x = torch.stack([area, raio_h, decliv, vazao_manning, area*raio_h, decliv*area], dim=-1)
        return self.rede(x)
