"""
Módulo 11: Embedding Temporal
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import numpy as np


class Time2Vec(nn.Module):
    """Camada Time2Vec para representação temporal aprendível."""
    
    def __init__(self, dimensao_entrada: int = 1, dimensao_saida: int = 32):
        super().__init__()
        self.w0 = nn.Parameter(torch.randn(dimensao_entrada, 1))
        self.b0 = nn.Parameter(torch.randn(1))
        self.w = nn.Parameter(torch.randn(dimensao_entrada, dimensao_saida - 1))
        self.b = nn.Parameter(torch.randn(dimensao_saida - 1))
        
    def forward(self, x):
        linear = torch.matmul(x, self.w0) + self.b0
        periodico = torch.sin(torch.matmul(x, self.w) + self.b)
        return torch.cat([linear, periodico], dim=-1)


class EmbeddingTemporal(nn.Module):
    """Gera embeddings temporais combinando múltiplas representações."""
    
    def __init__(self, dimensao: int = 64, max_sequencia: int = 365):
        super().__init__()
        self.dimensao = dimensao
        self.max_sequencia = max_sequencia
        
        # Embedding posicional sinusoidal
        self.embedding_posicional = self._criar_embedding_posicional()
        
        # Time2Vec
        self.time2vec = Time2Vec(1, dimensao // 2)
        
        # Embeddings para componentes cíclicos
        self.embed_mes = nn.Embedding(12, dimensao // 4)
        self.embed_dia_semana = nn.Embedding(7, dimensao // 4)
        
        # Projeção final
        self.projecao = nn.Linear(dimensao + dimensao // 2, dimensao)
        
    def _criar_embedding_posicional(self) -> torch.Tensor:
        """Cria embedding posicional sinusoidal."""
        posicao = torch.arange(self.max_sequencia).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.dimensao, 2) * 
                            (-np.log(10000.0) / self.dimensao))
        pe = torch.zeros(self.max_sequencia, self.dimensao)
        pe[:, 0::2] = torch.sin(posicao * div_term)
        pe[:, 1::2] = torch.cos(posicao * div_term)
        return nn.Parameter(pe, requires_grad=False)
    
    def forward(self, tempo: torch.Tensor, mes: torch.Tensor = None, 
                dia_semana: torch.Tensor = None) -> torch.Tensor:
        batch_size, seq_len = tempo.shape[:2]
        
        # Embedding posicional
        posicoes = torch.arange(seq_len, device=tempo.device)
        embed_pos = self.embedding_posicional[posicoes]
        
        # Time2Vec
        t2v = self.time2vec(tempo.unsqueeze(-1) if tempo.dim() == 2 else tempo)
        
        # Combina embeddings
        if mes is not None and dia_semana is not None:
            embed_mes = self.embed_mes(mes % 12)
            embed_dia = self.embed_dia_semana(dia_semana % 7)
            combinado = torch.cat([embed_pos.expand(batch_size, -1, -1), t2v, 
                                   embed_mes, embed_dia], dim=-1)
        else:
            combinado = torch.cat([embed_pos.expand(batch_size, -1, -1), t2v], dim=-1)
        
        return self.projecao(combinado)
