"""
Módulo 08: Detector de Anomalias
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class DetectorAnomalias:
    """Detecta outliers e anomalias nos dados."""
    
    def __init__(self, metodo: str = 'iqr', limiar: float = 1.5):
        self.metodo = metodo
        self.limiar = limiar
        self.limites = {}
        
    def ajustar(self, dados: pd.DataFrame, colunas: List[str] = None) -> 'DetectorAnomalias':
        """Calcula limites para detecção de anomalias."""
        if colunas is None:
            colunas = dados.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in colunas:
            valores = dados[col].dropna()
            if self.metodo == 'iqr':
                q1, q3 = valores.quantile([0.25, 0.75])
                iqr = q3 - q1
                self.limites[col] = {'min': q1 - self.limiar*iqr, 'max': q3 + self.limiar*iqr}
            elif self.metodo == 'zscore':
                media, std = valores.mean(), valores.std()
                self.limites[col] = {'min': media - self.limiar*std, 'max': media + self.limiar*std}
        return self
    
    def detectar(self, dados: pd.DataFrame) -> pd.DataFrame:
        """Retorna máscara booleana de anomalias."""
        anomalias = pd.DataFrame(index=dados.index)
        for col, lim in self.limites.items():
            if col in dados.columns:
                anomalias[col] = (dados[col] < lim['min']) | (dados[col] > lim['max'])
        return anomalias
    
    def remover_anomalias(self, dados: pd.DataFrame) -> pd.DataFrame:
        """Remove linhas com anomalias."""
        anomalias = self.detectar(dados)
        mask = ~anomalias.any(axis=1)
        return dados[mask].copy()
    
    def substituir_anomalias(self, dados: pd.DataFrame, metodo: str = 'limite') -> pd.DataFrame:
        """Substitui anomalias por valores limites ou mediana."""
        resultado = dados.copy()
        for col, lim in self.limites.items():
            if col not in resultado.columns:
                continue
            if metodo == 'limite':
                resultado[col] = resultado[col].clip(lim['min'], lim['max'])
            elif metodo == 'mediana':
                mediana = resultado[col].median()
                mask = (resultado[col] < lim['min']) | (resultado[col] > lim['max'])
                resultado.loc[mask, col] = mediana
        return resultado
    
    def contar_anomalias(self, dados: pd.DataFrame) -> Dict:
        """Conta anomalias por coluna."""
        anomalias = self.detectar(dados)
        return anomalias.sum().to_dict()
