"""
Módulo 15: Fusão de Embeddings
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn


class FusaoEmbeddings(nn.Module):
    """Funde múltiplos embeddings em representação unificada."""
    
    def __init__(self, dimensao: int = 64, num_embeddings: int = 4):
        super().__init__()
        self.dimensao = dimensao
        
        # Atenção multimodal
        self.atencao = nn.MultiheadAttention(dimensao, num_heads=4, batch_first=True)
        
        # Gate de fusão
        self.gate = nn.Sequential(
            nn.Linear(dimensao * num_embeddings, dimensao),
            nn.Sigmoid()
        )
        
        # MLP de fusão
        self.mlp_fusao = nn.Sequential(
            nn.Linear(dimensao * num_embeddings, dimensao * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dimensao * 2, dimensao),
            nn.LayerNorm(dimensao)
        )
        
        # Projeção final
        self.projecao = nn.Linear(dimensao * 2, dimensao)
        
    def forward(self, embed_temporal: torch.Tensor, embed_espacial: torch.Tensor,
                embed_climatico: torch.Tensor, embed_topografico: torch.Tensor) -> torch.Tensor:
        # Empilha embeddings
        embeddings = torch.stack([embed_temporal, embed_espacial, 
                                  embed_climatico, embed_topografico], dim=1)
        
        # Self-attention entre embeddings
        attn_out, _ = self.atencao(embeddings, embeddings, embeddings)
        attn_pooled = attn_out.mean(dim=1)
        
        # Concatenação
        concat = torch.cat([embed_temporal, embed_espacial, 
                           embed_climatico, embed_topografico], dim=-1)
        
        # Gate
        gate = self.gate(concat)
        
        # MLP
        mlp_out = self.mlp_fusao(concat)
        
        # Fusão com gate
        gated = gate * mlp_out
        
        # Combinação final
        final = torch.cat([gated, attn_pooled], dim=-1)
        
        return self.projecao(final)
