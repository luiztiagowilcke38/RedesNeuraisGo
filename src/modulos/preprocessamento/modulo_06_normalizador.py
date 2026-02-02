"""
Módulo 06: Normalizador de Dados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import torch


class NormalizadorDados:
    """Normaliza dados usando diferentes estratégias de scaling."""
    
    def __init__(self):
        self.parametros = {}
        self.colunas_numericas = []
        
    def ajustar(self, dados: pd.DataFrame, colunas: List[str] = None, 
                metodo: str = 'minmax') -> 'NormalizadorDados':
        """Ajusta os parâmetros de normalização."""
        if colunas is None:
            colunas = dados.select_dtypes(include=[np.number]).columns.tolist()
        self.colunas_numericas = colunas
        
        for col in colunas:
            valores = dados[col].dropna()
            if metodo == 'minmax':
                self.parametros[col] = {'min': valores.min(), 'max': valores.max(), 'metodo': 'minmax'}
            elif metodo == 'zscore':
                self.parametros[col] = {'media': valores.mean(), 'std': valores.std(), 'metodo': 'zscore'}
            elif metodo == 'robust':
                q1, q3 = valores.quantile([0.25, 0.75])
                self.parametros[col] = {'mediana': valores.median(), 'iqr': q3-q1, 'metodo': 'robust'}
        return self
    
    def transformar(self, dados: pd.DataFrame) -> pd.DataFrame:
        """Aplica a normalização aos dados."""
        resultado = dados.copy()
        for col in self.colunas_numericas:
            if col not in self.parametros or col not in dados.columns:
                continue
            p = self.parametros[col]
            if p['metodo'] == 'minmax':
                denom = p['max'] - p['min']
                resultado[col] = (dados[col] - p['min']) / (denom if denom != 0 else 1)
            elif p['metodo'] == 'zscore':
                resultado[col] = (dados[col] - p['media']) / (p['std'] if p['std'] != 0 else 1)
            elif p['metodo'] == 'robust':
                resultado[col] = (dados[col] - p['mediana']) / (p['iqr'] if p['iqr'] != 0 else 1)
        return resultado
    
    def ajustar_transformar(self, dados: pd.DataFrame, colunas: List[str] = None,
                            metodo: str = 'minmax') -> pd.DataFrame:
        return self.ajustar(dados, colunas, metodo).transformar(dados)
    
    def inverter(self, dados: pd.DataFrame) -> pd.DataFrame:
        """Inverte a normalização."""
        resultado = dados.copy()
        for col in self.colunas_numericas:
            if col not in self.parametros or col not in dados.columns:
                continue
            p = self.parametros[col]
            if p['metodo'] == 'minmax':
                resultado[col] = dados[col] * (p['max'] - p['min']) + p['min']
            elif p['metodo'] == 'zscore':
                resultado[col] = dados[col] * p['std'] + p['media']
        return resultado
    
    def para_tensor(self, dados: pd.DataFrame) -> torch.Tensor:
        """Converte DataFrame normalizado para tensor PyTorch."""
        return torch.tensor(dados[self.colunas_numericas].values, dtype=torch.float32)
