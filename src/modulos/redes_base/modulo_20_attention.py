"""
Módulo 20: Rede de Atenção
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import math


class RedeAttention(nn.Module):
    """Mecanismo de atenção multi-head com suporte a diferentes tipos."""
    
    def __init__(self, dimensao: int = 64, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dimensao = dimensao
        self.num_heads = num_heads
        self.head_dim = dimensao // num_heads
        
        self.q_proj = nn.Linear(dimensao, dimensao)
        self.k_proj = nn.Linear(dimensao, dimensao)
        self.v_proj = nn.Linear(dimensao, dimensao)
        self.out_proj = nn.Linear(dimensao, dimensao)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor = None, 
                value: torch.Tensor = None, mascara: torch.Tensor = None) -> torch.Tensor:
        if key is None:
            key = query
        if value is None:
            value = query
            
        batch_size, seq_len, _ = query.shape
        
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mascara is not None:
            scores = scores.masked_fill(mascara == 0, float('-inf'))
        
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dimensao)
        
        return self.out_proj(attn_output), attn_weights


class SelfAttentionBlock(nn.Module):
    """Bloco de self-attention com conexão residual."""
    
    def __init__(self, dimensao: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = RedeAttention(dimensao, num_heads, dropout)
        self.norm1 = nn.LayerNorm(dimensao)
        self.norm2 = nn.LayerNorm(dimensao)
        self.ffn = nn.Sequential(
            nn.Linear(dimensao, dimensao * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimensao * 4, dimensao),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attention(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x
