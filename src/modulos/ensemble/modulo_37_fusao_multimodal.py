"""
Módulo 37: Fusão Multimodal
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class FusaoMultiModal(nn.Module):
    """Funde previsões de múltiplas modalidades."""
    
    def __init__(self, num_modalidades: int = 4, dim_entrada: int = 64, dim_saida: int = 1):
        super().__init__()
        
        # Atenção entre modalidades
        self.atencao = nn.MultiheadAttention(dim_entrada, num_heads=4, batch_first=True)
        
        # Gate de fusão por modalidade
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(dim_entrada, 1), nn.Sigmoid())
            for _ in range(num_modalidades)
        ])
        
        # Fusão final
        self.fusao = nn.Sequential(
            nn.Linear(dim_entrada * num_modalidades, dim_entrada),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim_entrada, dim_saida)
        )
        
        self.norm = nn.LayerNorm(dim_saida)
        
    def forward(self, modalidades: list) -> torch.Tensor:
        """modalidades: lista de tensores (batch, dim_entrada)."""
        # Empilha modalidades
        stacked = torch.stack(modalidades, dim=1)  # (batch, num_mod, dim)
        
        # Self-attention
        attn_out, _ = self.atencao(stacked, stacked, stacked)
        
        # Aplica gates
        gated = []
        for i, (gate, mod) in enumerate(zip(self.gates, modalidades)):
            peso = gate(mod)
            gated.append(attn_out[:, i] * peso)
        
        # Concatena e funde
        concat = torch.cat(gated, dim=-1)
        saida = self.fusao(concat)
        
        return self.norm(saida)
