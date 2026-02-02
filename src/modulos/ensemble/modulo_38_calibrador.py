"""
Módulo 38: Calibrador Probabilístico
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibradorProbabilistico(nn.Module):
    """Calibra probabilidades de previsão."""
    
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes
        
        # Temperature scaling
        self.temperatura = nn.Parameter(torch.ones(1))
        
        # Platt scaling
        self.platt_a = nn.Parameter(torch.ones(num_classes))
        self.platt_b = nn.Parameter(torch.zeros(num_classes))
        
        # Rede de calibração
        self.calibrador = nn.Sequential(
            nn.Linear(num_classes, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
        
    def temperature_scaling(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperatura
    
    def platt_scaling(self, logits: torch.Tensor) -> torch.Tensor:
        return self.platt_a * logits + self.platt_b
    
    def forward(self, logits: torch.Tensor, metodo: str = 'temperature') -> torch.Tensor:
        if metodo == 'temperature':
            logits_cal = self.temperature_scaling(logits)
        elif metodo == 'platt':
            logits_cal = self.platt_scaling(logits)
        else:
            logits_cal = self.calibrador(logits)
        return F.softmax(logits_cal, dim=-1)
    
    def expected_calibration_error(self, probs: torch.Tensor, labels: torch.Tensor, 
                                    num_bins: int = 10) -> torch.Tensor:
        """Calcula ECE (Expected Calibration Error)."""
        confidencias, previsoes = probs.max(dim=-1)
        acertos = (previsoes == labels).float()
        
        ece = torch.tensor(0.0, device=probs.device)
        for i in range(num_bins):
            limite_inf = i / num_bins
            limite_sup = (i + 1) / num_bins
            
            mascara = (confidencias > limite_inf) & (confidencias <= limite_sup)
            if mascara.sum() > 0:
                acc_bin = acertos[mascara].mean()
                conf_bin = confidencias[mascara].mean()
                ece += mascara.sum() * torch.abs(acc_bin - conf_bin)
        
        return ece / len(labels)
