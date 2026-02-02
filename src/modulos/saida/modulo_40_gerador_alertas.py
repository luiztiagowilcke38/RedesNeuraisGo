"""
Módulo 40: Gerador de Alertas
Autor: Luiz Tiago Wilcke
"""

import torch
import torch.nn as nn
from typing import Dict, List
from datetime import datetime


class GeradorAlertas(nn.Module):
    """Sistema de geração de alertas de enchente."""
    
    def __init__(self, limiares: Dict[str, float] = None):
        super().__init__()
        
        self.limiares = limiares or {
            'atencao': 0.3,
            'alerta': 0.5,
            'alerta_maximo': 0.7,
            'emergencia': 0.85
        }
        
        self.cores = {
            'normal': '#00FF00',
            'atencao': '#FFFF00',
            'alerta': '#FFA500',
            'alerta_maximo': '#FF4500',
            'emergencia': '#FF0000'
        }
        
        # Rede para refinar limiares baseada em contexto
        self.refinador = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
            nn.Sigmoid()
        )
        
    def determinar_nivel_alerta(self, probabilidade: float) -> Dict:
        """Determina o nível de alerta baseado na probabilidade."""
        if probabilidade >= self.limiares['emergencia']:
            nivel = 'emergencia'
            mensagem = 'EMERGÊNCIA: Risco de enchente iminente!'
        elif probabilidade >= self.limiares['alerta_maximo']:
            nivel = 'alerta_maximo'
            mensagem = 'ALERTA MÁXIMO: Prepare-se para possível enchente'
        elif probabilidade >= self.limiares['alerta']:
            nivel = 'alerta'
            mensagem = 'ALERTA: Condições favoráveis a enchente'
        elif probabilidade >= self.limiares['atencao']:
            nivel = 'atencao'
            mensagem = 'ATENÇÃO: Monitore as condições climáticas'
        else:
            nivel = 'normal'
            mensagem = 'Situação normal'
            
        return {
            'nivel': nivel,
            'cor': self.cores[nivel],
            'mensagem': mensagem,
            'probabilidade': probabilidade,
            'timestamp': datetime.now().isoformat()
        }
    
    def gerar_alertas_batch(self, probabilidades: torch.Tensor, 
                            municipios: List[str]) -> List[Dict]:
        """Gera alertas para múltiplos municípios."""
        alertas = []
        probs = probabilidades.detach().cpu().numpy()
        
        for prob, municipio in zip(probs, municipios):
            alerta = self.determinar_nivel_alerta(float(prob))
            alerta['municipio'] = municipio
            alertas.append(alerta)
            
        return alertas
    
    def forward(self, features: torch.Tensor, probabilidades: torch.Tensor) -> torch.Tensor:
        """Refina limiares baseado no contexto."""
        ajustes = self.refinador(features[:, :8] if features.shape[-1] >= 8 else features)
        return probabilidades * (1 + 0.1 * ajustes.mean(dim=-1, keepdim=True))
    
    def resumo_alertas(self, alertas: List[Dict]) -> Dict:
        """Gera resumo dos alertas."""
        contagem = {'normal': 0, 'atencao': 0, 'alerta': 0, 'alerta_maximo': 0, 'emergencia': 0}
        for a in alertas:
            contagem[a['nivel']] += 1
        return {
            'total': len(alertas),
            'contagem_por_nivel': contagem,
            'municipios_criticos': [a['municipio'] for a in alertas if a['nivel'] in ['emergencia', 'alerta_maximo']]
        }
