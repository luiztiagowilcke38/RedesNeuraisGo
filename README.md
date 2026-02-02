# Modelo de Previsão de Enchentes no Brasil

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Autor

**Luiz Tiago Wilcke**

## Descrição

Sistema avançado de previsão de enchentes utilizando **40 módulos de redes neurais** para análise de risco em municípios brasileiros. O modelo integra técnicas de deep learning como LSTM, GRU, Transformers, Graph Neural Networks, VAE, Normalizing Flows, GANs, e Physics-Informed Neural Networks.

## Arquitetura

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MODELO DE PREVISÃO DE ENCHENTES                   │
│                         40 Módulos de Redes Neurais                  │
├─────────────────────────────────────────────────────────────────────┤
│  Dados (5)        │  Pré-processamento (5)  │  Embeddings (5)       │
│  ├─ Pluviométrico │  ├─ Normalizador        │  ├─ Temporal          │
│  ├─ Hidrológico   │  ├─ Tratador Faltantes  │  ├─ Espacial          │
│  ├─ Topográfico   │  ├─ Detector Anomalias  │  ├─ Climático         │
│  ├─ Climático     │  ├─ Gerador Features    │  ├─ Topográfico       │
│  └─ Municípios    │  └─ Balanceador         │  └─ Fusão             │
├─────────────────────────────────────────────────────────────────────┤
│  Redes Base (7)           │  Redes Espaciais (5)                    │
│  ├─ LSTM Bidirecional     │  ├─ Graph Convolutional Network         │
│  ├─ GRU                   │  ├─ Graph Attention Network             │
│  ├─ Transformer           │  ├─ Spatio-Temporal GNN                 │
│  ├─ CNN 1D                │  ├─ Difusão em Grafos                   │
│  ├─ Multi-Head Attention  │  └─ Multiescala                         │
│  ├─ Residual Network      │                                         │
│  └─ Autoencoder           │                                         │
├─────────────────────────────────────────────────────────────────────┤
│  Redes Avançadas (7)      │  Ensemble (4)      │  Saída (2)         │
│  ├─ VAE                   │  ├─ Stacking       │  ├─ Preditor Risco │
│  ├─ Normalizing Flows     │  ├─ Boosting       │  └─ Gerador Alertas│
│  ├─ GAN                   │  ├─ Fusão Modal    │                    │
│  ├─ Contrastiva           │  └─ Calibrador     │                    │
│  ├─ Meta-Learning         │                    │                    │
│  ├─ Neural ODE            │                    │                    │
│  └─ PINN                  │                    │                    │
└─────────────────────────────────────────────────────────────────────┘
```

## Estrutura do Projeto

```
ModeloEnchentes2/
├── main.py                 # Script principal
├── requirements.txt        # Dependências
├── README.md              # Documentação
├── src/
│   ├── modulos/
│   │   ├── dados/         # Módulos 1-5: Coleta de dados
│   │   ├── preprocessamento/  # Módulos 6-10: Pré-processamento
│   │   ├── embeddings/    # Módulos 11-15: Embeddings
│   │   ├── redes_base/    # Módulos 16-22: Redes base
│   │   ├── redes_espaciais/  # Módulos 23-27: Redes espaciais
│   │   ├── redes_avancadas/  # Módulos 28-34: Redes avançadas
│   │   ├── ensemble/      # Módulos 35-38: Ensemble
│   │   └── saida/         # Módulos 39-40: Saída
│   └── visualizacao/      # Módulo de visualização
├── dados/                 # Dados e projeções
├── modelos/               # Modelos salvos
└── graficos/              # Gráficos gerados
```

## Módulos Implementados

### Dados (5 módulos)
1. **ColectorDadosPluviometricos** - Coleta dados de precipitação
2. **ColectorDadosHidrologicos** - Dados de rios e bacias
3. **ColectorDadosTopograficos** - Dados de relevo e terreno
4. **ColectorDadosClimaticos** - Variáveis meteorológicas
5. **ProcessadorDadosMunicipais** - Dados geográficos dos municípios

### Pré-processamento (5 módulos)
6. **NormalizadorDados** - Normalização Min-Max, Z-score, Robust
7. **TratadorValoresFaltantes** - Imputação de dados
8. **DetectorAnomalias** - Identificação de outliers
9. **GeradorFeatures** - Engenharia de features
10. **BalanceadorClasses** - SMOTE, oversampling, undersampling

### Embeddings (5 módulos)
11. **EmbeddingTemporal** - Time2Vec, posicional sinusoidal
12. **EmbeddingEspacial** - Codificação de coordenadas
13. **EmbeddingClimatico** - Representação climática
14. **EmbeddingTopografico** - Representação de terreno
15. **FusaoEmbeddings** - Fusão multimodal

### Redes Neurais Base (7 módulos)
16. **RedeLSTM** - LSTM bidirecional
17. **RedeGRU** - Gated Recurrent Unit
18. **RedeTransformerTemporal** - Transformer com atenção causal
19. **RedeCNN1D** - CNN 1D para séries temporais
20. **RedeAttention** - Multi-head attention
21. **RedeResidual** - Blocos residuais
22. **RedeAutoencoder** - Representação latente

### Redes Espaciais (5 módulos)
23. **RedeGCN** - Graph Convolutional Network
24. **RedeGAT** - Graph Attention Network
25. **RedeSTGNN** - Spatio-Temporal GNN
26. **RedeDifusaoGrafos** - Difusão de informação
27. **RedeMultiescala** - Análise multiescala

### Redes Avançadas (7 módulos)
28. **RedeVAE** - Variational Autoencoder
29. **RedeNormalizingFlows** - Fluxos normalizadores
30. **RedeGAN** - Generative Adversarial Network
31. **RedeContrastiva** - Aprendizado contrastivo
32. **RedeMetaLearning** - Adaptação rápida (MAML)
33. **RedeNeuralODE** - Equações diferenciais neurais
34. **RedePINN** - Physics-Informed Neural Network

### Ensemble (4 módulos)
35. **EnsembleStacking** - Stacking de modelos
36. **EnsembleBoosting** - Gradient boosting neural
37. **FusaoMultiModal** - Fusão de previsões
38. **CalibradorProbabilistico** - Calibração de probabilidades

### Saída (2 módulos)
39. **PreditorRisco** - Classificação de níveis de risco
40. **GeradorAlertas** - Sistema de alertas

## Instalação

```bash
# Clone o repositório
cd /caminho/para/ModeloEnchentes2

# Instale as dependências
pip install -r requirements.txt
```

## Uso

```bash
# Execute o modelo principal
python main.py
```

## Saídas

O modelo gera:

- **15 gráficos** de visualização em `graficos/`
- **Projeções 2026-2035** em `dados/projecoes_enchentes_2026_2035.csv`
- **Modelo treinado** em `modelos/modelo_enchentes.pt`
- **Histórico de treinamento** em `dados/historico_treinamento.csv`

## Gráficos Gerados

1. Mapa de calor de risco por município
2. Séries temporais de precipitação
3. Curvas de aprendizado
4. Matriz de confusão
5. Curva ROC/AUC
6. Importância de features
7. Distribuição de probabilidades
8. Visualização de atenção temporal
9. Grafo de conectividade dos municípios
10. Comparação de modelos
11. Projeções futuras
12. Análise de incerteza
13. Correlação entre variáveis
14. Histograma de riscos
15. Diagrama de arquitetura

## Tecnologias

- **Python 3.10+**
- **PyTorch 2.0+** - Deep learning
- **NumPy/Pandas** - Manipulação de dados
- **Matplotlib/Seaborn** - Visualização
- **Scikit-learn** - Métricas

## Licença

MIT License

---

**Autor: Luiz Tiago Wilcke**
