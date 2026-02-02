"""
Módulo 07: Tratador de Valores Faltantes
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class TratadorValoresFaltantes:
    """Trata valores faltantes usando diversas estratégias de imputação."""
    
    def __init__(self, estrategia: str = 'media'):
        self.estrategia = estrategia
        self.valores_imputacao = {}
        
    def ajustar(self, dados: pd.DataFrame, colunas: List[str] = None) -> 'TratadorValoresFaltantes':
        """Calcula valores para imputação."""
        if colunas is None:
            colunas = dados.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in colunas:
            valores = dados[col].dropna()
            if self.estrategia == 'media':
                self.valores_imputacao[col] = valores.mean()
            elif self.estrategia == 'mediana':
                self.valores_imputacao[col] = valores.median()
            elif self.estrategia == 'moda':
                self.valores_imputacao[col] = valores.mode().iloc[0] if len(valores.mode()) > 0 else valores.mean()
            elif self.estrategia == 'zero':
                self.valores_imputacao[col] = 0
        return self
    
    def transformar(self, dados: pd.DataFrame) -> pd.DataFrame:
        """Aplica imputação aos dados."""
        resultado = dados.copy()
        for col, valor in self.valores_imputacao.items():
            if col in resultado.columns:
                resultado[col] = resultado[col].fillna(valor)
        return resultado
    
    def ajustar_transformar(self, dados: pd.DataFrame, colunas: List[str] = None) -> pd.DataFrame:
        return self.ajustar(dados, colunas).transformar(dados)
    
    def imputar_interpolacao(self, dados: pd.DataFrame, colunas: List[str] = None) -> pd.DataFrame:
        """Imputa usando interpolação temporal."""
        resultado = dados.copy()
        if colunas is None:
            colunas = dados.select_dtypes(include=[np.number]).columns.tolist()
        for col in colunas:
            if col in resultado.columns:
                resultado[col] = resultado[col].interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
        return resultado
    
    def relatorio_faltantes(self, dados: pd.DataFrame) -> pd.DataFrame:
        """Gera relatório de valores faltantes."""
        total = len(dados)
        faltantes = dados.isnull().sum()
        pct = (faltantes / total * 100).round(2)
        return pd.DataFrame({'faltantes': faltantes, 'percentual': pct})
