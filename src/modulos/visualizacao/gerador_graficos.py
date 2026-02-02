"""
Módulo de Visualização: Gerador de Gráficos
Autor: Luiz Tiago Wilcke
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve, auc
from typing import Dict, List, Optional
import networkx as nx

class GeradorGraficos:
    """Gera visualizações para o modelo de previsão de enchentes."""
    
    def __init__(self, diretorio_saida: str = 'graficos'):
        self.diretorio_saida = Path(diretorio_saida)
        self.diretorio_saida.mkdir(parents=True, exist_ok=True)
        
        # Configuração de estilo
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("viridis")
        self.dpi = 300
        
    def salvar_grafico(self, nome: str):
        plt.tight_layout()
        plt.savefig(self.diretorio_saida / f"{nome}.png", dpi=self.dpi)
        plt.close()

    def gerar_todos_graficos(self, dados: Dict):
        """Orquestra a geração de todos os gráficos."""
        print("Gerando gráficos...")
        self.mapa_calor_risco(dados['df_resultados'])
        self.series_temporais(dados['historico_precipitacao'])
        self.curvas_aprendizado(dados['historico_treino'])
        self.matriz_confusao(dados['y_real'], dados['y_pred_classe'])
        self.curva_roc(dados['y_real'], dados['y_pred_probs'])
        self.importancia_features(dados['feature_importance'])
        self.distribuicao_probabilidades(dados['y_pred_probs'])
        self.visualizacao_atencao(dados['atencao_weights'])
        self.grafo_conectividade(dados['matriz_adjacencia'])
        self.comparacao_modelos(dados['metricas_modelos'])
        self.projecoes_futuras(dados['projecoes'])
        self.analise_incerteza(dados['incerteza'])
        self.correlacao_variaveis(dados['df_features'])
        self.histograma_riscos(dados['df_resultados'])
        
        # Novos gráficos
        if 'bacia_hidrografica' in dados['df_resultados'].columns:
            self.mapa_rios_bacias(dados['df_resultados'])
        if 'historico_hidro' in dados:
            self.series_rios(dados['historico_hidro'])
            
        self.diagrama_arquitetura() # Placeholder ou esquemático
        print(f"Gráficos salvos em: {self.diretorio_saida}")

    def mapa_calor_risco(self, df: pd.DataFrame):
        """1. Mapa de calor de risco por município"""
        plt.figure(figsize=(12, 8))
        
        # Plot colorido por risco
        scatter = plt.scatter(df['longitude'], df['latitude'], 
                            c=df['risco_prob'], cmap='RdYlGn_r', 
                            s=df.get('populacao', 100000) / 5000, alpha=0.6, edgecolors='k')
        
        # Adicionar nomes das cidades (apenas principais)
        for i, row in df.iterrows():
            if row['risco_prob'] > 0.6 or row.get('populacao', 0) > 1000000:
                plt.annotate(row['nome_municipio'], (row['longitude'], row['latitude']),
                            fontsize=8, xytext=(5, 5), textcoords='offset points')

        plt.colorbar(scatter, label='Probabilidade de Risco')
        plt.title('Mapa de Calor de Risco de Enchentes (Dados Reais)')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        self.salvar_grafico('01_mapa_calor_risco')

    def mapa_rios_bacias(self, df: pd.DataFrame):
        """16. Visualização de Rios e Bacias"""
        if 'bacia_hidrografica' not in df.columns: return

        plt.figure(figsize=(12, 8))
        
        bacias = df['bacia_hidrografica'].unique()
        cores = sns.color_palette("tab10", len(bacias))
        mapa_cores = dict(zip(bacias, cores))
        
        for bacia in bacias:
            df_bacia = df[df['bacia_hidrografica'] == bacia]
            plt.scatter(df_bacia['longitude'], df_bacia['latitude'],
                       label=bacia, color=mapa_cores[bacia], s=100, alpha=0.7)
            
        plt.title('Distribuição das Bacias Hidrográficas')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.legend(title='Bacia')
        self.salvar_grafico('16_mapa_rios_bacias')

    def series_rios(self, df_hidro: pd.DataFrame):
        """17. Nível dos Rios ao longo do tempo"""
        plt.figure(figsize=(12, 6))
        cidades = df_hidro['nome_municipio'].unique()[:5] # Top 5
        
        for cidade in cidades:
            dados = df_hidro[df_hidro['nome_municipio'] == cidade]
            if len(dados) > 0:
                plt.plot(dados['data'], dados['nivel_rio_m'], label=cidade)
                
        plt.axhline(y=2.0, color='r', linestyle='--', label='Nível de Alerta')
        plt.title('Monitoramento do Nível dos Rios')
        plt.xlabel('Data')
        plt.ylabel('Nível (m)')
        plt.legend()
        self.salvar_grafico('17_series_rios')

    def series_temporais(self, df: pd.DataFrame):
        """2. Séries temporais de precipitação"""
        plt.figure(figsize=(12, 6))
        cidades_amostra = df['nome_municipio'].unique()[:3]
        for cidade in cidades_amostra:
            dados_cidade = df[df['nome_municipio'] == cidade]
            plt.plot(dados_cidade['data'], dados_cidade['precipitacao_mm'], label=cidade)
        plt.title('Séries Temporais de Precipitação (Amostra)')
        plt.legend()
        plt.xlabel('Data')
        plt.ylabel('Precipitação (mm)')
        self.salvar_grafico('02_series_temporais')

    def curvas_aprendizado(self, history: Dict):
        """3. Curvas de aprendizado"""
        plt.figure(figsize=(10, 6))
        plt.plot(history['loss_treino'], label='Treino')
        plt.plot(history['loss_val'], label='Validação')
        plt.title('Curvas de Aprendizado (Loss)')
        plt.xlabel('Época')
        plt.ylabel('Loss')
        plt.legend()
        self.salvar_grafico('03_curvas_aprendizado')

    def matriz_confusao(self, y_real, y_pred):
        """4. Matriz de confusão"""
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_real, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Matriz de Confusão')
        plt.ylabel('Real')
        plt.xlabel('Predito')
        self.salvar_grafico('04_matriz_confusao')

    def curva_roc(self, y_real, y_probs):
        """5. Curva ROC/AUC (binário para classe crítica vs resto ou multiclasse)"""
        # Simplificação: Crítico (3) vs Resto
        y_bin = (np.array(y_real) == 3).astype(int)
        y_score = np.array(y_probs)[:, 3] if isinstance(y_probs, list) else y_probs[:, 3]
        
        fpr, tpr, _ = roc_curve(y_bin, y_score)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Curva ROC (Risco Crítico)')
        plt.legend(loc="lower right")
        self.salvar_grafico('05_curva_roc')

    def importancia_features(self, importancias: Dict):
        """6. Importância de features"""
        plt.figure(figsize=(10, 8))
        features = list(importancias.keys())
        valores = list(importancias.values())
        indices = np.argsort(valores)
        
        plt.barh(range(len(indices)), [valores[i] for i in indices], align='center')
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.title('Importância das Features')
        self.salvar_grafico('06_importancia_features')

    def distribuicao_probabilidades(self, probs):
        """7. Distribuição de probabilidades"""
        plt.figure(figsize=(10, 6))
        max_probs = np.max(probs, axis=1)
        sns.histplot(max_probs, kde=True)
        plt.title('Distribuição de Confiança do Modelo')
        plt.xlabel('Maior Probabilidade')
        self.salvar_grafico('07_distribuicao_probabilidades')

    def visualizacao_atencao(self, weights):
        """8. Visualização de atenção temporal"""
        if weights is None: return
        plt.figure(figsize=(12, 4))
        sns.heatmap(weights, cmap='viridis')
        plt.title('Pesos de Atenção Temporal')
        self.salvar_grafico('08_atencao_temporal')

    def grafo_conectividade(self, adj_matrix):
        """9. Grafo de conectividade dos municípios"""
        plt.figure(figsize=(10, 10))
        G = nx.from_numpy_array(adj_matrix[:50, :50]) # Amostra para não poluir
        pos = nx.spring_layout(G)
        nx.draw(G, pos, node_size=50, node_color='blue', alpha=0.6, with_labels=False)
        plt.title('Grafo de Conectividade (Amostra)')
        self.salvar_grafico('09_grafo_conectividade')

    def comparacao_modelos(self, metricas: Dict):
        """10. Comparação de modelos"""
        plt.figure(figsize=(10, 6))
        modelos = list(metricas.keys())
        scores = list(metricas.values())
        plt.bar(modelos, scores)
        plt.title('Comparação de Desempenho dos Modelos')
        plt.ylabel('Acurácia')
        self.salvar_grafico('10_comparacao_modelos')

    def projecoes_futuras(self, df_proj):
        """11. Projeções futuras"""
        plt.figure(figsize=(12, 6))
        anos = df_proj['ano'].unique()
        media_risco = df_proj.groupby('ano')['risco_medio'].mean()
        plt.plot(anos, media_risco, marker='o', linestyle='-')
        plt.title('Projeção Média de Risco (2026-2035)')
        plt.xlabel('Ano')
        plt.ylabel('Risco Médio Estimado')
        self.salvar_grafico('11_projecoes_futuras')

    def analise_incerteza(self, incertezas):
        """12. Análise de incerteza"""
        plt.figure(figsize=(10, 6))
        sns.histplot(incertezas, kde=True, color='orange')
        plt.title('Distribuição de Incerteza (Entropia)')
        self.salvar_grafico('12_analise_incerteza')

    def correlacao_variaveis(self, df):
        """13. Correlação entre variáveis"""
        plt.figure(figsize=(10, 10))
        corr = df.corr()
        sns.heatmap(corr, cmap='coolwarm', center=0)
        plt.title('Matriz de Correlação')
        self.salvar_grafico('13_correlacao_variaveis')

    def histograma_riscos(self, df):
        """14. Histograma de riscos"""
        plt.figure(figsize=(8, 6))
        sns.countplot(x='classe_risco', data=df, order=['Baixo', 'Médio', 'Alto', 'Crítico'])
        plt.title('Contagem de Municípios por Nível de Risco')
        self.salvar_grafico('14_histograma_riscos')

    def diagrama_arquitetura(self):
        """15. Diagrama de arquitetura (simplificado)"""
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "Arquitetura Híbrida 40 Módulos\n(Ver README para detalhes)", 
                 ha='center', va='center', fontsize=20, 
                 bbox=dict(boxstyle="round,pad=1", fc="#eeeeee", ec="black"))
        plt.axis('off')
        plt.title('Diagrama da Arquitetura')
        self.salvar_grafico('15_diagrama_arquitetura')
