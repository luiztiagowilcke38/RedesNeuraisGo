"""
Módulo 10: Balanceador de Classes
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Tuple
import torch


class BalanceadorClasses:
    """Balanceia classes desbalanceadas para treinamento."""
    
    def __init__(self, metodo: str = 'oversample', semente: int = 42):
        self.metodo = metodo
        self.semente = semente
        np.random.seed(semente)
        self.pesos_classes = None
        
    def calcular_pesos(self, rotulos: np.ndarray) -> np.ndarray:
        """Calcula pesos inversamente proporcionais à frequência."""
        classes, contagens = np.unique(rotulos, return_counts=True)
        total = len(rotulos)
        pesos = total / (len(classes) * contagens)
        self.pesos_classes = dict(zip(classes, pesos))
        return np.array([self.pesos_classes[r] for r in rotulos])
    
    def oversample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Oversampling da classe minoritária."""
        classes, contagens = np.unique(y, return_counts=True)
        max_contagem = contagens.max()
        X_res, y_res = [X], [y]
        
        for classe in classes:
            mask = y == classe
            n_amostras = max_contagem - mask.sum()
            if n_amostras > 0:
                indices = np.random.choice(np.where(mask)[0], n_amostras, replace=True)
                X_res.append(X[indices])
                y_res.append(y[indices])
        
        return np.vstack(X_res), np.concatenate(y_res)
    
    def undersample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Undersampling da classe majoritária."""
        classes, contagens = np.unique(y, return_counts=True)
        min_contagem = contagens.min()
        
        indices = []
        for classe in classes:
            mask = np.where(y == classe)[0]
            indices.extend(np.random.choice(mask, min_contagem, replace=False))
        
        return X[indices], y[indices]
    
    def balancear(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Aplica balanceamento conforme método configurado."""
        if self.metodo == 'oversample':
            return self.oversample(X, y)
        elif self.metodo == 'undersample':
            return self.undersample(X, y)
        elif self.metodo == 'smote':
            return self._smote_simples(X, y)
        return X, y
    
    def _smote_simples(self, X: np.ndarray, y: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Implementação simplificada de SMOTE."""
        classes, contagens = np.unique(y, return_counts=True)
        max_contagem = contagens.max()
        X_res, y_res = [X], [y]
        
        for classe in classes:
            mask = y == classe
            X_classe = X[mask]
            n_sinteticas = max_contagem - mask.sum()
            
            if n_sinteticas > 0 and len(X_classe) > 1:
                sinteticas = []
                for _ in range(n_sinteticas):
                    idx = np.random.randint(len(X_classe))
                    vizinho_idx = np.random.randint(len(X_classe))
                    diff = X_classe[vizinho_idx] - X_classe[idx]
                    sinteticas.append(X_classe[idx] + np.random.random() * diff)
                X_res.append(np.array(sinteticas))
                y_res.append(np.full(n_sinteticas, classe))
        
        return np.vstack(X_res), np.concatenate(y_res)
    
    def obter_pesos_tensor(self, rotulos: np.ndarray) -> torch.Tensor:
        """Retorna pesos como tensor para loss function."""
        pesos = self.calcular_pesos(rotulos)
        return torch.tensor(pesos, dtype=torch.float32)
