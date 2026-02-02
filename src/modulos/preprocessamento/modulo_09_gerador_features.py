"""
Módulo 09: Gerador de Features
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import List


class GeradorFeatures:
    """Gera features derivadas para modelos de previsão."""
    
    def __init__(self):
        self.features_geradas = []
        
    def criar_lags(self, dados: pd.DataFrame, coluna: str, lags: List[int]) -> pd.DataFrame:
        """Cria features de lag temporal."""
        resultado = dados.copy()
        for lag in lags:
            nome = f'{coluna}_lag_{lag}'
            resultado[nome] = dados[coluna].shift(lag)
            self.features_geradas.append(nome)
        return resultado
    
    def criar_medias_moveis(self, dados: pd.DataFrame, coluna: str, 
                            janelas: List[int]) -> pd.DataFrame:
        """Cria médias móveis."""
        resultado = dados.copy()
        for janela in janelas:
            nome = f'{coluna}_mm_{janela}'
            resultado[nome] = dados[coluna].rolling(window=janela, min_periods=1).mean()
            self.features_geradas.append(nome)
        return resultado
    
    def criar_features_temporais(self, dados: pd.DataFrame, 
                                  coluna_data: str = 'data') -> pd.DataFrame:
        """Extrai features da coluna de data."""
        resultado = dados.copy()
        if coluna_data in dados.columns:
            dt = pd.to_datetime(dados[coluna_data])
            resultado['dia_ano'] = dt.dt.dayofyear
            resultado['dia_semana'] = dt.dt.dayofweek
            resultado['mes'] = dt.dt.month
            resultado['trimestre'] = dt.dt.quarter
            resultado['ano'] = dt.dt.year
            # Codificação cíclica
            resultado['mes_sin'] = np.sin(2 * np.pi * dt.dt.month / 12)
            resultado['mes_cos'] = np.cos(2 * np.pi * dt.dt.month / 12)
            resultado['dia_sin'] = np.sin(2 * np.pi * dt.dt.dayofyear / 365)
            resultado['dia_cos'] = np.cos(2 * np.pi * dt.dt.dayofyear / 365)
            self.features_geradas.extend(['dia_ano', 'dia_semana', 'mes', 'trimestre', 
                                          'ano', 'mes_sin', 'mes_cos', 'dia_sin', 'dia_cos'])
        return resultado
    
    def criar_interacoes(self, dados: pd.DataFrame, 
                         pares: List[tuple]) -> pd.DataFrame:
        """Cria features de interação entre variáveis."""
        resultado = dados.copy()
        for col1, col2 in pares:
            if col1 in dados.columns and col2 in dados.columns:
                nome = f'{col1}_x_{col2}'
                resultado[nome] = dados[col1] * dados[col2]
                self.features_geradas.append(nome)
        return resultado
    
    def criar_estatisticas_janela(self, dados: pd.DataFrame, coluna: str,
                                   janela: int) -> pd.DataFrame:
        """Cria estatísticas em janela deslizante."""
        resultado = dados.copy()
        resultado[f'{coluna}_std_{janela}'] = dados[coluna].rolling(window=janela, min_periods=1).std()
        resultado[f'{coluna}_min_{janela}'] = dados[coluna].rolling(window=janela, min_periods=1).min()
        resultado[f'{coluna}_max_{janela}'] = dados[coluna].rolling(window=janela, min_periods=1).max()
        return resultado
