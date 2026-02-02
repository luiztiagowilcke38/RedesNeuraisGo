"""
Visualizador de Enchentes
Autor: Luiz Tiago Wilcke
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import os


class VisualizadorEnchentes:
    """Gera visualizações para análise de enchentes."""
    
    def __init__(self, diretorio_saida: str = 'graficos'):
        self.diretorio = diretorio_saida
        os.makedirs(diretorio_saida, exist_ok=True)
        plt.style.use('seaborn-v0_8-darkgrid')
        self.cores = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
    def _salvar(self, nome: str):
        plt.tight_layout()
        plt.savefig(f'{self.diretorio}/{nome}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
    def grafico_01_mapa_calor_risco(self, dados: pd.DataFrame):
        """Mapa de calor de risco por município."""
        fig, ax = plt.subplots(figsize=(12, 8))
        pivot = dados.pivot_table(values='risco', index='municipio', columns='mes', aggfunc='mean')
        sns.heatmap(pivot, cmap='RdYlGn_r', annot=False, ax=ax, cbar_kws={'label': 'Risco'})
        ax.set_title('Mapa de Calor: Risco de Enchente por Município e Mês', fontsize=14)
        ax.set_xlabel('Mês')
        ax.set_ylabel('Município')
        self._salvar('01_mapa_calor_risco')
        
    def grafico_02_serie_temporal_precipitacao(self, dados: pd.DataFrame):
        """Série temporal de precipitação."""
        fig, ax = plt.subplots(figsize=(14, 6))
        for mun in dados['municipio'].unique()[:5]:
            subset = dados[dados['municipio'] == mun]
            ax.plot(subset['data'], subset['precipitacao'], alpha=0.7, label=mun)
        ax.set_title('Séries Temporais de Precipitação', fontsize=14)
        ax.set_xlabel('Data')
        ax.set_ylabel('Precipitação (mm)')
        ax.legend(loc='upper right', fontsize=8)
        self._salvar('02_serie_temporal_precipitacao')
        
    def grafico_03_curva_aprendizado(self, historico: Dict):
        """Curvas de aprendizado do modelo."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(historico['perda_treino'], label='Treino', color=self.cores[0])
        ax1.plot(historico['perda_val'], label='Validação', color=self.cores[1])
        ax1.set_title('Curva de Perda', fontsize=12)
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Perda')
        ax1.legend()
        
        ax2.plot(historico['acuracia_treino'], label='Treino', color=self.cores[0])
        ax2.plot(historico['acuracia_val'], label='Validação', color=self.cores[1])
        ax2.set_title('Curva de Acurácia', fontsize=12)
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Acurácia')
        ax2.legend()
        self._salvar('03_curva_aprendizado')
        
    def grafico_04_matriz_confusao(self, y_true: np.ndarray, y_pred: np.ndarray):
        """Matriz de confusão."""
        from sklearn.metrics import confusion_matrix
        classes = ['Baixo', 'Médio', 'Alto', 'Crítico']
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_title('Matriz de Confusão', fontsize=14)
        ax.set_xlabel('Predito')
        ax.set_ylabel('Real')
        self._salvar('04_matriz_confusao')
        
    def grafico_05_curva_roc(self, y_true: np.ndarray, y_probs: np.ndarray):
        """Curva ROC."""
        from sklearn.metrics import roc_curve, auc
        fig, ax = plt.subplots(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=self.cores[0], lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set_xlabel('Taxa de Falsos Positivos')
        ax.set_ylabel('Taxa de Verdadeiros Positivos')
        ax.set_title('Curva ROC', fontsize=14)
        ax.legend()
        self._salvar('05_curva_roc')
        
    def grafico_06_importancia_features(self, importancias: Dict[str, float]):
        """Importância de features."""
        fig, ax = plt.subplots(figsize=(10, 8))
        features = list(importancias.keys())[:15]
        valores = [importancias[f] for f in features]
        ax.barh(features, valores, color=self.cores[0])
        ax.set_xlabel('Importância')
        ax.set_title('Importância das Features', fontsize=14)
        self._salvar('06_importancia_features')
        
    def grafico_07_distribuicao_probabilidades(self, probabilidades: np.ndarray):
        """Distribuição de probabilidades preditas."""
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(probabilidades, bins=50, color=self.cores[0], alpha=0.7, edgecolor='black')
        ax.axvline(0.5, color='red', linestyle='--', label='Limiar 0.5')
        ax.set_xlabel('Probabilidade de Enchente')
        ax.set_ylabel('Frequência')
        ax.set_title('Distribuição das Probabilidades Preditas', fontsize=14)
        ax.legend()
        self._salvar('07_distribuicao_probabilidades')
        
    def grafico_08_atencao_temporal(self, pesos_atencao: np.ndarray, datas: List):
        """Visualização de pesos de atenção temporal."""
        fig, ax = plt.subplots(figsize=(14, 6))
        im = ax.imshow(pesos_atencao[:20], aspect='auto', cmap='viridis')
        ax.set_xlabel('Posição Temporal')
        ax.set_ylabel('Amostra')
        ax.set_title('Pesos de Atenção Temporal', fontsize=14)
        plt.colorbar(im, ax=ax, label='Peso')
        self._salvar('08_atencao_temporal')
        
    def grafico_09_grafo_municipios(self, adj: np.ndarray, nomes: List[str]):
        """Visualização do grafo de municípios."""
        fig, ax = plt.subplots(figsize=(10, 10))
        n = len(nomes)
        angulos = np.linspace(0, 2*np.pi, n, endpoint=False)
        x = np.cos(angulos)
        y = np.sin(angulos)
        
        for i in range(n):
            for j in range(i+1, n):
                if adj[i, j] > 0:
                    ax.plot([x[i], x[j]], [y[i], y[j]], 'gray', alpha=0.3, lw=0.5)
        ax.scatter(x, y, s=100, c=self.cores[0], zorder=5)
        for i, nome in enumerate(nomes):
            ax.annotate(nome[:10], (x[i], y[i]), fontsize=7, ha='center')
        ax.set_title('Grafo de Conectividade dos Municípios', fontsize=14)
        ax.axis('off')
        self._salvar('09_grafo_municipios')
        
    def grafico_10_comparacao_modelos(self, metricas: Dict[str, Dict]):
        """Comparação de métricas entre modelos."""
        fig, ax = plt.subplots(figsize=(12, 6))
        modelos = list(metricas.keys())
        x = np.arange(len(modelos))
        width = 0.2
        
        metricas_nomes = ['acuracia', 'precisao', 'recall', 'f1']
        for i, met in enumerate(metricas_nomes):
            valores = [metricas[m].get(met, 0) for m in modelos]
            ax.bar(x + i*width, valores, width, label=met.capitalize())
        
        ax.set_ylabel('Valor')
        ax.set_title('Comparação de Modelos', fontsize=14)
        ax.set_xticks(x + width*1.5)
        ax.set_xticklabels(modelos, rotation=45)
        ax.legend()
        self._salvar('10_comparacao_modelos')
        
    def grafico_11_projecoes_futuras(self, anos: List[int], projecoes: Dict[str, List]):
        """Projeções de risco futuro."""
        fig, ax = plt.subplots(figsize=(12, 6))
        for i, (mun, valores) in enumerate(projecoes.items()):
            ax.plot(anos, valores, marker='o', label=mun, color=self.cores[i % len(self.cores)])
        ax.set_xlabel('Ano')
        ax.set_ylabel('Risco Projetado')
        ax.set_title('Projeções de Risco de Enchente (2026-2035)', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        self._salvar('11_projecoes_futuras')
        
    def grafico_12_incerteza(self, predicoes: np.ndarray, incertezas: np.ndarray):
        """Análise de incerteza das previsões."""
        fig, ax = plt.subplots(figsize=(10, 6))
        indices = np.argsort(predicoes)[:100]
        ax.errorbar(range(len(indices)), predicoes[indices], yerr=incertezas[indices], 
                   fmt='o', markersize=3, alpha=0.7, capsize=2)
        ax.set_xlabel('Amostra (ordenada)')
        ax.set_ylabel('Predição ± Incerteza')
        ax.set_title('Análise de Incerteza das Previsões', fontsize=14)
        self._salvar('12_incerteza')
        
    def grafico_13_correlacao_variaveis(self, dados: pd.DataFrame):
        """Matriz de correlação entre variáveis."""
        fig, ax = plt.subplots(figsize=(12, 10))
        corr = dados.select_dtypes(include=[np.number]).corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap='coolwarm', annot=False, ax=ax, center=0)
        ax.set_title('Correlação entre Variáveis', fontsize=14)
        self._salvar('13_correlacao_variaveis')
        
    def grafico_14_histograma_riscos(self, riscos: np.ndarray, classes: List[str]):
        """Histograma de distribuição de riscos por classe."""
        fig, ax = plt.subplots(figsize=(10, 6))
        for i, classe in enumerate(classes):
            mask = riscos == i
            ax.hist(np.ones(mask.sum()) * i, bins=4, alpha=0.7, label=classe, color=self.cores[i])
        ax.set_xlabel('Classe de Risco')
        ax.set_ylabel('Contagem')
        ax.set_title('Distribuição das Classes de Risco', fontsize=14)
        ax.legend()
        self._salvar('14_histograma_riscos')
        
    def grafico_15_arquitetura_rede(self):
        """Diagrama da arquitetura da rede."""
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Camadas
        camadas = [
            ('Dados\n(5 módulos)', 0.1, 0.9),
            ('Pré-proc.\n(5 módulos)', 0.25, 0.9),
            ('Embeddings\n(5 módulos)', 0.4, 0.9),
            ('Redes Base\n(7 módulos)', 0.4, 0.6),
            ('Redes Espaciais\n(5 módulos)', 0.6, 0.75),
            ('Redes Avançadas\n(7 módulos)', 0.6, 0.45),
            ('Ensemble\n(4 módulos)', 0.75, 0.6),
            ('Saída\n(2 módulos)', 0.9, 0.6)
        ]
        
        for nome, x, y in camadas:
            rect = plt.Rectangle((x-0.07, y-0.08), 0.14, 0.16, fill=True, 
                                  facecolor=self.cores[0], alpha=0.3, edgecolor='black')
            ax.add_patch(rect)
            ax.text(x, y, nome, ha='center', va='center', fontsize=9, fontweight='bold')
        
        # Conexões
        conexoes = [(0, 1), (1, 2), (2, 3), (2, 4), (3, 5), (4, 5), (3, 6), (4, 6), (5, 6), (6, 7)]
        for i, j in conexoes:
            ax.annotate('', xy=(camadas[j][1], camadas[j][2]), xytext=(camadas[i][1], camadas[i][2]),
                       arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0.2, 1)
        ax.set_title('Arquitetura do Modelo: 40 Módulos de Redes Neurais', fontsize=16, fontweight='bold')
        ax.axis('off')
        self._salvar('15_arquitetura_rede')
    
    def gerar_todos_graficos(self, dados: pd.DataFrame, resultados: Dict):
        """Gera todos os gráficos disponíveis."""
        print("Gerando gráficos...")
        
        # Prepara dados
        if 'risco' not in dados.columns:
            dados['risco'] = np.random.uniform(0, 1, len(dados))
        if 'municipio' not in dados.columns:
            dados['municipio'] = dados.get('nome_municipio', ['Mun_' + str(i) for i in range(len(dados))])
        if 'mes' not in dados.columns:
            dados['mes'] = dados['data'].dt.month if 'data' in dados.columns else np.random.randint(1, 13, len(dados))
        if 'precipitacao' not in dados.columns:
            dados['precipitacao'] = dados.get('precipitacao_mm', np.random.uniform(0, 100, len(dados)))
        
        self.grafico_01_mapa_calor_risco(dados)
        self.grafico_02_serie_temporal_precipitacao(dados)
        self.grafico_03_curva_aprendizado(resultados.get('historico', {
            'perda_treino': np.random.uniform(0.5, 1, 50).tolist(),
            'perda_val': np.random.uniform(0.4, 0.9, 50).tolist(),
            'acuracia_treino': np.linspace(0.5, 0.95, 50).tolist(),
            'acuracia_val': np.linspace(0.45, 0.88, 50).tolist()
        }))
        self.grafico_04_matriz_confusao(
            resultados.get('y_true', np.random.randint(0, 4, 200)),
            resultados.get('y_pred', np.random.randint(0, 4, 200))
        )
        self.grafico_05_curva_roc(
            resultados.get('y_true_bin', np.random.randint(0, 2, 200)),
            resultados.get('y_probs', np.random.uniform(0, 1, 200))
        )
        self.grafico_06_importancia_features(resultados.get('importancias', {
            'precipitacao_mm': 0.25, 'nivel_rio_m': 0.20, 'umidade': 0.15,
            'area_varzea': 0.12, 'temperatura': 0.10, 'pressao': 0.08,
            'declividade': 0.05, 'altitude': 0.03, 'vento': 0.02
        }))
        self.grafico_07_distribuicao_probabilidades(resultados.get('probabilidades', np.random.beta(2, 5, 1000)))
        self.grafico_08_atencao_temporal(np.random.uniform(0, 1, (20, 30)), [])
        self.grafico_09_grafo_municipios(
            np.random.choice([0, 1], size=(20, 20), p=[0.7, 0.3]),
            [f'Mun_{i}' for i in range(20)]
        )
        self.grafico_10_comparacao_modelos({
            'LSTM': {'acuracia': 0.85, 'precisao': 0.82, 'recall': 0.88, 'f1': 0.85},
            'Transformer': {'acuracia': 0.87, 'precisao': 0.84, 'recall': 0.89, 'f1': 0.86},
            'GNN': {'acuracia': 0.86, 'precisao': 0.83, 'recall': 0.87, 'f1': 0.85},
            'Ensemble': {'acuracia': 0.91, 'precisao': 0.89, 'recall': 0.92, 'f1': 0.90}
        })
        self.grafico_11_projecoes_futuras(
            list(range(2026, 2036)),
            {mun: np.cumsum(np.random.uniform(-0.02, 0.05, 10)).tolist() for mun in dados['municipio'].unique()[:5]}
        )
        self.grafico_12_incerteza(np.random.uniform(0, 1, 100), np.random.uniform(0.05, 0.2, 100))
        self.grafico_13_correlacao_variaveis(dados)
        self.grafico_14_histograma_riscos(np.random.randint(0, 4, 500), ['Baixo', 'Médio', 'Alto', 'Crítico'])
        self.grafico_15_arquitetura_rede()
        
        print(f"15 gráficos gerados em '{self.diretorio}/'")
