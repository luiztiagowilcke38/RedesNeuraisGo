"""
Módulo 32: Meta-Learning (MAML-inspired)
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
from copy import deepcopy


class RedeMetaLearning(nn.Module):
    """Rede para adaptação rápida a novos municípios."""
    
    def __init__(self, dim_entrada: int = 64, dim_oculta: int = 128, dim_saida: int = 1):
        super().__init__()
        
        self.rede = nn.Sequential(
            nn.Linear(dim_entrada, dim_oculta),
            nn.ReLU(),
            nn.Linear(dim_oculta, dim_oculta),
            nn.ReLU(),
            nn.Linear(dim_oculta, dim_saida)
        )
        
        self.lr_interna = 0.01
        self.passos_internos = 5
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x)
    
    def adaptar(self, x_suporte: torch.Tensor, y_suporte: torch.Tensor) -> nn.Module:
        """Adapta modelo a nova tarefa usando gradiente."""
        modelo_adaptado = deepcopy(self)
        
        for _ in range(self.passos_internos):
            pred = modelo_adaptado(x_suporte)
            perda = nn.functional.mse_loss(pred, y_suporte)
            
            grads = torch.autograd.grad(perda, modelo_adaptado.parameters(), create_graph=True)
            
            for param, grad in zip(modelo_adaptado.parameters(), grads):
                param.data = param.data - self.lr_interna * grad
                
        return modelo_adaptado
    
    def meta_forward(self, x_suporte: torch.Tensor, y_suporte: torch.Tensor,
                     x_query: torch.Tensor) -> torch.Tensor:
        """Forward com adaptação interna."""
        modelo_adaptado = self.adaptar(x_suporte, y_suporte)
        return modelo_adaptado(x_query)


class CondicionadorTarefa(nn.Module):
    """Gera condicionamento baseado na tarefa."""
    
    def __init__(self, dim_tarefa: int = 32, dim_oculta: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim_tarefa, dim_oculta),
            nn.ReLU(),
            nn.Linear(dim_oculta, dim_oculta)
        )
        
    def forward(self, contexto: torch.Tensor) -> torch.Tensor:
        return self.encoder(contexto)
