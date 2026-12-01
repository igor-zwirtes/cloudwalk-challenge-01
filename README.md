# CloudWalk Challenge 1 — Explicabilidade de Modelo de Risco de Crédito

Este repositório contém a solução do primeiro desafio técnico da CloudWalk, cujo objetivo é avaliar a explicabilidade local de um modelo pré-treinado de classificação de risco de crédito.

O experimento utiliza **SHAP (SHapley Additive exPlanations)**, por meio da implementação nativa do CatBoost, para analisar as contribuições das características em previsões individuais. Também são avaliadas a fidelidade matemática das explicações, sua estabilidade diante de pequenas perturbações nos dados e o desempenho computacional do método.

## 1. Objetivos

O experimento foi desenvolvido para:

- Gerar explicações locais para três solicitações com diferentes níveis de risco previsto.
- Identificar as características que mais contribuem para cada previsão.
- Verificar a fidelidade das explicações em relação à saída original do modelo.
- Avaliar a estabilidade das explicações diante de pequenas alterações nas entradas.
- Medir o tempo necessário para preparar o experimento e gerar explicações individuais.

O modelo pré-treinado fornecido no desafio foi mantido sem alterações. Não foram realizados novos treinamentos.

## 2. Estrutura do projeto

```text
cloudwalk-challenge-01/
│
├── 01-explicabilidade/
│   │
│   ├── dados/                         # Dados e modelo fornecidos
│   │   ├── treino.csv
│   │   ├── validacao.csv
│   │   ├── teste.csv
│   │   ├── features.json
│   │   ├── metadados.json
│   │   └── modelo/
│   │       └── catboost.cbm
│   │
│   ├── scripts/                       # Scripts dos experimentos
│   │   ├── selecionar_casos.py
│   │   ├── gerar_explicacoes.py
│   │   ├── analisar_explicacoes.py
│   │   ├── visualizar_explicacoes.py
│   │   ├── avaliar_estabilidade.py
│   │   └── avaliar_desempenho.py
│   │
│   ├── testes/
│   │   └── test_shap_catboost.py
│   │
│   ├── resultados/                    # Resultados gerados
│   │   ├── casos_selecionados.csv
│   │   ├── explicacoes_shap.csv
│   │   ├── estabilidade_detalhes.csv
│   │   ├── estabilidade_resumo.csv
│   │   ├── desempenho_resumo.csv
│   │   └── desempenho_preparacao.csv
│   │
│   ├── analise_explicabilidade.ipynb
│   └── relatorio.tex
│
├── pyproject.toml
├── uv.lock
└── README.md
```

Os arquivos em `dados/` correspondem aos dados, metadados e modelo disponibilizados para o desafio. Os scripts, o notebook e o relatório foram desenvolvidos durante a solução.

## 3. Ambiente e dependências

O projeto utiliza Python 3.12 e o gerenciador de dependências [uv](https://docs.astral.sh/uv/).

As principais bibliotecas utilizadas são:

| Biblioteca | Versão |
|---|---:|
| CatBoost | 1.2.8 |
| SHAP | 0.48.0 |
| NumPy | 2.2.6 |
| Pandas | 2.2.3 |
| Matplotlib | 3.10.3 |
| scikit-learn | 1.6.1 |
| SciPy | 1.15.3 |

As versões completas das dependências são registradas em `uv.lock`. O SHAP está incluído na dependência opcional de explicabilidade.

### Instalação

No PowerShell, a partir da raiz do repositório:

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-explainability"

uv sync --frozen --extra explainability

Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

Os comandos seguintes utilizam o interpretador do ambiente criado:

```powershell
$PYTHON = ".\.venv-explainability\Scripts\python.exe"
```

## 4. Metodologia

### 4.1. Método de explicabilidade

Foi utilizado o SHAP nativo do CatBoost, por meio de `ShapValues`. Essa implementação permite calcular contribuições para modelos que utilizam variáveis numéricas e categóricas.

O conjunto de referência (*background*) foi composto por 100 observações amostradas aleatoriamente do conjunto de treinamento, com semente 42.

As contribuições são calculadas na escala de saída bruta do modelo (`RawFormulaVal`), correspondente aos log-odds. Assim:

- Valores SHAP positivos aumentam a saída bruta do modelo.
- Valores SHAP negativos reduzem a saída bruta do modelo.
- A soma das contribuições com o valor-base reconstrói a saída bruta prevista.

As contribuições não representam efeitos causais nem variações diretas em pontos percentuais da probabilidade.

### 4.2. Seleção dos casos

Foram selecionadas três solicitações do conjunto de teste, escolhidas pelas probabilidades previstas mais próximas dos percentis 10%, 50% e 90%.

| Categoria | Solicitação | Probabilidade prevista |
|---|---|---:|
| Baixo risco | S0007173 | 6,45% |
| Médio risco | S0016371 | 17,97% |
| Alto risco | S0005455 | 53,47% |

As categorias representam níveis de risco previsto pelo modelo, e não classes de inadimplência observada. As três solicitações selecionadas possuem rótulo observado igual a zero.

### 4.3. Fidelidade

A fidelidade foi avaliada verificando se a soma do valor-base com as contribuições SHAP reconstrói a saída bruta produzida pelo CatBoost.

Para as três solicitações originais, foram obtidos:

- Erro absoluto médio: `3.70e-16`
- Erro absoluto máximo: `6.66e-16`

Os resultados confirmam a propriedade de aditividade das explicações, dentro da precisão numérica de ponto flutuante. A reconstrução também foi verificada nas observações perturbadas, com erros próximos à precisão numérica da máquina.

Essa medida não avalia a acurácia preditiva do modelo, mas a fidelidade matemática da decomposição SHAP em relação à saída bruta do próprio modelo.

### 4.4. Estabilidade

Foram geradas 20 perturbações para cada solicitação, totalizando 60 observações perturbadas.

As explicações foram comparadas utilizando:

- **Correlação de Spearman:** preservação da ordenação das contribuições.
- **Jaccard Top 5:** similaridade entre os cinco atributos de maior contribuição absoluta.
- **Variação relativa SHAP:** alteração relativa na magnitude das contribuições.
- **Variação absoluta da probabilidade:** diferença absoluta entre as probabilidades previstas, expressa em pontos percentuais.

As perturbações foram aplicadas respeitando os domínios das variáveis e, quando pertinente, preservando relações entre variáveis monetárias.

### 4.5. Desempenho

Foram realizadas medições repetidas para avaliar o custo computacional da preparação do experimento e da geração de explicações individuais.

Após um aquecimento, foram realizadas dez medições por solicitação. O tempo individual inclui a preparação da observação e o cálculo dos valores SHAP, com o modelo e o conjunto de referência previamente carregados.

A preparação inicial foi medida separadamente, considerando cinco repetições.

## 5. Resultados

### 5.1. Estabilidade

| Solicitação | Spearman médio | Jaccard Top 5 | Variação relativa SHAP | Variação absoluta da probabilidade |
|---|---:|---:|---:|---:|
| Baixo risco | 0,901 | 0,867 | 11,41% | 1,73 p.p. |
| Médio risco | 0,908 | 1,000 | 17,69% | 4,72 p.p. |
| Alto risco | 0,884 | 0,983 | 28,23% | 11,58 p.p. |

Os resultados indicam uma preservação relativamente alta da ordenação das contribuições e, em geral, dos cinco atributos mais relevantes. Entretanto, a magnitude das contribuições apresenta variações, especialmente no caso de alto risco.

A probabilidade prevista também pode mudar de maneira relevante diante das perturbações. O caso de alto risco apresentou a maior variação média absoluta, de 11,58 pontos percentuais. Portanto, a preservação do ranking das características não implica necessariamente estabilidade das magnitudes das explicações ou da previsão do modelo.

### 5.2. Desempenho computacional

| Solicitação | Tempo médio por explicação |
|---|---:|
| S0007173 | 104,80 ms |
| S0016371 | 105,02 ms |
| S0005455 | 97,06 ms |
| **Média geral** | **102,29 ms** |

A preparação inicial apresentou tempo médio de 47,46 ms, considerando cinco medições.

Os tempos individuais ficaram próximos de 102 ms por explicação nas condições testadas.

## 6. Como reproduzir os experimentos

Os comandos abaixo devem ser executados a partir da raiz do repositório, no PowerShell, após a instalação das dependências.

Defina o interpretador:

```powershell
$PYTHON = ".\.venv-explainability\Scripts\python.exe"
```

Execute os scripts na seguinte ordem:

**1. Seleção dos casos**

```powershell
& $PYTHON .\01-explicabilidade\scripts\selecionar_casos.py
```

**2. Geração das explicações SHAP**

```powershell
& $PYTHON .\01-explicabilidade\scripts\gerar_explicacoes.py
```

**3. Análise das contribuições**

```powershell
& $PYTHON .\01-explicabilidade\scripts\analisar_explicacoes.py
```

**4. Visualização das explicações**

```powershell
& $PYTHON .\01-explicabilidade\scripts\visualizar_explicacoes.py
```

**5. Avaliação da estabilidade**

```powershell
& $PYTHON .\01-explicabilidade\scripts\avaliar_estabilidade.py
```

**6. Avaliação do desempenho**

```powershell
& $PYTHON .\01-explicabilidade\scripts\avaliar_desempenho.py
```

**7. Teste da reconstrução SHAP**

```powershell
& $PYTHON .\01-explicabilidade\testes\test_shap_catboost.py
```

Os scripts geram os arquivos de resultados utilizados na análise. Para consultar a interpretação dos resultados, tabelas e visualizações, abra `01-explicabilidade/analise_explicabilidade.ipynb`.

> Os comandos pressupõem que os arquivos estejam organizados conforme a estrutura apresentada e que os scripts utilizem caminhos relativos à localização dos próprios arquivos.

## 7. Notebook e relatório

O projeto inclui dois documentos complementares:

- **`analise_explicabilidade.ipynb`**: apresenta a análise dos resultados, tabelas, visualizações e interpretação das métricas.
- **`relatorio.tex`**: relatório técnico conciso com a metodologia, os principais resultados e as limitações do experimento.

O relatório também pode ser compilado em PDF utilizando uma distribuição LaTeX compatível.

## 8. Limitações

Os dados utilizados são sintéticos, e a análise de explicabilidade foi realizada sobre apenas três solicitações. A avaliação de estabilidade está restrita ao procedimento específico de perturbação adotado.

A fidelidade avaliada corresponde à reconstrução matemática da saída bruta do modelo, não à qualidade das previsões em relação aos resultados reais.

As contribuições SHAP descrevem o comportamento do modelo para observações específicas e não devem ser interpretadas como relações causais.

Além disso, a estabilidade da ordenação das contribuições não garante que suas magnitudes ou as probabilidades previstas permaneçam próximas diante de alterações nas entradas.

Portanto, os resultados demonstram a viabilidade técnica do método no modelo estudado, mas não permitem generalizações sobre seu comportamento em dados reais ou em ambiente de produção.

## 9. Conclusão

O experimento demonstrou que o SHAP nativo do CatBoost permite produzir explicações locais aditivas para o modelo de risco de crédito avaliado, incluindo variáveis numéricas e categóricas.

A reconstrução da saída bruta apresentou erro numérico desprezível. As avaliações de estabilidade revelaram que a ordenação das contribuições tende a ser preservada sob as perturbações adotadas, embora suas magnitudes e as probabilidades previstas possam variar de maneira relevante.

O custo computacional observado foi de aproximadamente 102 ms por explicação nas condições testadas, indicando viabilidade para a geração de explicações individuais nesse cenário.

A interpretação dos resultados deve considerar as limitações do conjunto sintético, a quantidade de casos analisados e o caráter não causal das contribuições SHAP.