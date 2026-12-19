# Pregão agitado no dia seguinte: dashboard do modelo de IA004

Dashboard da entrega final de **IA004 — Aprendizado de Máquina Supervisionado: Algoritmos e
Metodologia** (pós-graduação em IA, UFRGS). Autor: **Paulo Luis Silva Marques**.

O app carrega o modelo serializado da entrega final, uma Regressão Logística, e calcula a pontuação
de um pregão a partir de valores escolhidos ou digitados na hora. O modelo estima se o retorno de uma
ação no pregão seguinte passará de 2%, para cima ou para baixo. Ele prevê o tamanho do movimento, não
a direção, e não serve para recomendar compra ou venda.

| Item | Link |
|---|---|
| App (Streamlit Community Cloud) | https://ia004-dashboard-pregao-agitado.streamlit.app/ |
| Notebook da entrega final (Colab) | https://colab.research.google.com/drive/1FhldRFinxegTk4j3N8_wqBadLWbg8deZ |
| Notebook das 5 sementes (Colab) | https://colab.research.google.com/drive/1hhoKoiXJ1p8c3gKwbwYgABDfo3vI581x |
| Base de dados | [`populacao.zip`](https://github.com/powmarx/probestat-ibov-amostragem/raw/main/dados/populacao.zip), do repositório [powmarx/probestat-ibov-amostragem](https://github.com/powmarx/probestat-ibov-amostragem) |

O app hiberna depois de um período sem acesso. Se aparecer a tela de app dormindo, basta clicar no
botão para acordá-lo, e o primeiro acesso demora um pouco.

## Páginas

1. **Prever.** Escolha uma ação e um pregão do teste. Os 12 campos são preenchidos com os valores
   desse pregão, e todos podem ser alterados. O app mostra a pontuação do modelo, a posição dela entre
   as pontuações do teste, a decisão no limiar 0,5 e a regra só `vol20` ao lado. Um aviso aparece
   quando um valor fica fora da faixa de 1% a 99% dos pregões do treino.
2. **Desempenho no teste.** AUC do modelo e da regra só `vol20`, curva ROC das duas, matriz de
   confusão no limiar 0,5 e pontuação média por decil comparada com a fração real de agitados.
3. **Por grupo.** AUC com IC 95%, FPR e FNR por setor, por faixa de `vol20`, por ano e por setor ×
   faixa de `vol20`, copiados do notebook da entrega final (seção 10.1). No cruzamento, uma coluna
   marca os grupos com menos de 30 linhas em uma das classes.

## Modelo

- Pipeline do notebook `IA004_final_PauloMarques.ipynb`: pré-processamento, seletor por importância
  de Random Forest com k = 12 e Regressão Logística com `C ≈ 0,0143` e `class_weight = 'balanced'`.
- Arquivo `modelo/IA004_modelo_final_PauloMarques.joblib`, com SHA-256
  `5115a968560ec83ca1cb78b591eaf53a8281a6a2bb257884b73ee756abeed767`, conferido pelos testes.
- No teste, a AUC é 0,663 (IC 95% de 0,650 a 0,676, por bootstrap de datas). A regra só `vol20`
  tem AUC 0,660.
- A pontuação não é uma probabilidade. Com `class_weight = 'balanced'`, o modelo dá números mais
  altos que a frequência real: no teste, a pontuação média é 0,466, e 31,4% dos pregões foram
  agitados.
- O limiar é fixo em 0,5, o mesmo do `predict()`. No teste, ele marca como agitados 25,3% dos pregões
  calmos e deixa de marcar 51,9% dos agitados.

**Como o modelo é carregado.** O seletor foi gravado com uma função de pontuação definida dentro do
notebook, e o arquivo guarda só a referência `__main__.pontua_rf`. Antes do `joblib.load`, o
`modelo.py` coloca em `__main__` uma função com esse nome. Na predição, o seletor usa as pontuações
já gravadas e não chama essa função. O app não retreina o modelo.

## Dados

- **Base:** cotações diárias de 40 ações da B3, de 31/10/2016 a 30/10/2026 (96.610 linhas), do
  repositório [powmarx/probestat-ibov-amostragem](https://github.com/powmarx/probestat-ibov-amostragem).
  A origem de cada coluna está descrita no README daquele repositório.
- **Split temporal** (`dados/split_ids.csv`, o mesmo do notebook): treino de 31/10/2016 a 05/05/2025
  (81.611 linhas) e teste de 07/05/2025 a 29/10/2026 (14.919 linhas). O pregão de 06/05/2025 fica de
  fora, porque o alvo dele usa o retorno de 07/05/2025, que já é teste.
- **`preparar_dados.py`** baixa o `populacao.zip` (ou lê uma cópia local), confere o SHA-256 do
  `populacao.csv` e do split e calcula o alvo e os atributos `vol5`, `vol20` e `ret5` como na seção
  1.1 do notebook. Ele grava `dados/teste.parquet` (as linhas do teste), `dados/faixas_treino.json`
  (mínimo, máximo, percentis 1 e 99 e categorias de cada atributo no treino, e os tercis de `vol20`) e
  `dados/manifesto.json` (SHA-256 das entradas e das saídas).
- **`dados/desagregado_teste.csv`:** a tabela por grupo do notebook (seção 10.1), copiada sem
  alteração.

### Atributos e alvo

| Coluna | Campo no app | Definição |
|---|---|---|
| `ret` | Retorno do dia (%) | fechamento ÷ fechamento anterior − 1 |
| `gap` | Gap de abertura (%) | abertura ÷ fechamento anterior − 1 |
| `intra` | Da abertura ao fechamento (%) | fechamento ÷ abertura − 1 |
| `amp` | Amplitude (%) | (máxima − mínima) ÷ fechamento anterior |
| `vol_rel` | Volume relativo | volume financeiro ÷ mediana dos 20 pregões anteriores |
| `ret_ibov` | Retorno do Ibovespa (%) | retorno do índice no mesmo pregão |
| `fg_ant` | Fear & Greed do pregão anterior | índice de humor do mercado B3, de 0 a 100, vazio antes de 09/10/2018 |
| `vol5` | Volatilidade de 5 pregões (%) | média do retorno absoluto nos 5 últimos pregões, incluindo o do dia |
| `vol20` | Volatilidade de 20 pregões (%) | média do retorno absoluto nos 20 últimos pregões, incluindo o do dia |
| `ret5` | Retorno de 5 pregões (%) | soma dos retornos dos 5 últimos pregões |
| `setor` | Setor | um dos 9 setores da B3 |
| `dia_semana` | Dia da semana | segunda a sexta |
| `agitado_amanha` | (alvo) | 1 quando o retorno absoluto do pregão seguinte passa de 2% |

Todos os atributos usam só o que se sabe no fechamento do pregão.

## Como rodar

Com Python 3.12, na pasta do repositório:

    python -m venv .venv
    .venv\Scripts\activate          (no Linux ou macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

Para gerar de novo os arquivos de `dados/`: `python preparar_dados.py`, ou
`python preparar_dados.py caminho/para/populacao.zip` com uma cópia local.

## Testes

    python -m pytest -q

Os testes conferem o SHA-256 do modelo e a configuração dele, a AUC do teste (0,6632) e a da regra só
`vol20` (0,660), a decisão no limiar 0,5 contra o `predict()`, as contagens e o manifesto dos dados.
Eles também abrem as três páginas com o `AppTest` do Streamlit, pontuam um pregão de cada ação e
conferem o aviso de valor fora da faixa e o caso sem Fear & Greed.

## Estrutura

    app.py                  navegação e estilo das notas
    app_pages/              as três páginas (prever, desempenho, grupos)
    comum.py                dados e modelo em cache, compartilhados pelas páginas
    modelo.py               carregamento do modelo, pontuação e decisão
    graficos.py             gráficos em Altair
    formato.py              números no formato brasileiro
    preparar_dados.py       gera os arquivos de dados/
    dados/                  teste, faixas do treino, split, tabela por grupo e manifesto
    modelo/                 o modelo serializado
    tests/                  testes com pytest

## Limitações

- O modelo quase empata com a regra só `vol20` (AUC 0,663 contra 0,660 no teste). A maior parte do
  que ele capta é a persistência da volatilidade recente.
- A pontuação não é uma probabilidade. Os decis da página Desempenho descrevem o teste e não servem
  para traduzir a pontuação de novos pregões.
- O teste cobre de 07/05/2025 a 29/10/2026. Uma mudança no regime do mercado pode mudar o desempenho.
- Com valores fora da faixa de 1% a 99% do treino, o app avisa que o modelo viu poucos pregões assim.
- O notebook rodou em Python 3.13.5, e o app usa Python 3.12, os dois com scikit-learn 1.9.1. Os
  testes conferem que a AUC do teste é a mesma do notebook.
