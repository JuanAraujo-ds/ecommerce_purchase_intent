# ecommerce-purchase-intent
Previsão de intenção de compra em e-commerce (EDA + ML) com o Online Shoppers Purchasing Intention Dataset (UCI). 

Projeto ponta a ponta de Data Science (auditoria, EDA estatística e classificação binária) para prever se uma sessão de e-commerce resulta em compra (`Revenue`), utilizando o **Online Shoppers Purchasing Intention Dataset** (UCI Machine Learning Repository, ID `468`).

> **Status:**
> - Fase 1 concluída (auditoria, limpeza e checkpoint dos dados processados em Parquet).
> - Fase 2 em progresso (análise exploratória dos dados).

## Problema de negócio
Identificar, com base no comportamento de navegação da sessão, visitantes com maior probabilidade de conversão, viabilizando decisões como disparo de incentivo, recuperação de sessão ou remarketing.

A variável `PageValues` é preservada na base tratada **apenas para um experimento** nas próximas fases, ficando fora do modelo principal para não enviesar o modelo principal.

## Estrutura atual
```text
ecommerce-purchase-intent/
├── data/
│   ├── raw/online_shoppers_intention.csv
│   └── processed/sessions_clean.parquet
├── notebooks/
│   └── limpeza.ipynb
│   └── analise_exploratoria.ipynb
└── README.md
```

## O que foi feito na Fase 1
- **Integridade:** 12.330 sessões × 18 colunas, 0 valores nulos, 0 negativos e 0 taxas fora de `[0, 1]`.
- **Padronização semântica:**
  - `Revenue` e `Weekend` convertidos para `int` (`0`/`1`).
  - `OperatingSystems`, `Browser`, `Region`, `TrafficType` e `VisitorType` convertidos para `category` (sem falsa ordinalidade).
  - `Month` padronizado (`June` → `Jun`) e convertido para `Categorical` ordenado de `Jan` a `Dec` (`Jan` e `Apr` são lacunas da coleta original, não tráfego zero).
- **Duplicatas:** 125 linhas extras idênticas (201 registros no total), todas com `Revenue = False`, `ProductRelated` ∈ `{1, 2}`, `ProductRelated_Duration = 0` e 0 conflitos de target em `X`. Mantidas na base por provável colisão de sessões rápidas de abandono sem `session_id`; o risco de vazamento será neutralizado via `StratifiedGroupKFold` na modelagem.
- **Consistência e extremos:** 0 registros com `páginas == 0` e `duração > 0`. Há sessões com `páginas > 0` e `duração == 0` (`Administrative`: 135; `Informational`: 226; `ProductRelated`: 717 — sendo 710 sem compra, 7 com compra e 95,3% com `BounceRates == 0.2`). `BounceRates` e `ExitRates` atingem teto em `0.20` já no percentil 95. Extremos (ex.: `ProductRelated_Duration` até ~17,8 h) foram mantidos para avaliação na EDA.
- **Saída:** base salva em `data/processed/sessions_clean.parquet` preservando tipos categóricos e ordenação.

## Roadmap
- [x] **Fase 1:** Auditoria, limpeza e checkpoint em Parquet
- [ ] **Fase 2:** EDA orientada a negócio e testes estatísticos (`Mann-Whitney U` e Qui-quadrado com tamanho de efeito)
- [ ] **Fase 3:** Engenharia de features, split agrupado (`StratifiedGroupKFold`) e modelagem (comparativo com e sem `PageValues`)
- [ ] **Fase 4:** Interpretabilidade, análise de erros e calibração
- [ ] **Fase 5:** Demo interativa em Streamlit e fechamento executivo

## Como reproduzir a Fase 1
1. Coloque `online_shoppers_intention.csv` em `data/raw/`.
2. Instale as dependências (`pandas`, `numpy` e `pyarrow`).
3. Execute `notebooks/limpeza.ipynb` do início ao fim para gerar `data/processed/sessions_clean.parquet`.

## Fonte dos dados
- [Online Shoppers Purchasing Intention Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+dataset) (DOI: `10.24432/C5F88Q`)
