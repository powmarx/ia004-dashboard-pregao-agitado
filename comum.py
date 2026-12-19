"""Carregamento em cache e números de referência usados pelas páginas."""
import json

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

import modelo as M

DADOS = M.RAIZ / 'dados'
URL_BASE = 'https://github.com/powmarx/probestat-ibov-amostragem'
DIAS_SEMANA = ['segunda', 'terça', 'quarta', 'quinta', 'sexta']


@st.cache_resource
def modelo():
    return M.carregar_modelo()


NOMES_MODELO = {'LogisticRegression': 'Regressão Logística'}


def nome_modelo():
    """Nome do classificador do modelo serializado, lido do próprio arquivo."""
    classe = type(modelo().named_steps['clf']).__name__
    return NOMES_MODELO.get(classe, classe)


@st.cache_data
def teste():
    return pd.read_parquet(DADOS / 'teste.parquet')


@st.cache_data
def faixas():
    return json.loads((DADOS / 'faixas_treino.json').read_text(encoding='utf-8'))


@st.cache_data
def referencias():
    """Números do teste citados nos textos, calculados com o modelo carregado."""
    t = teste()
    s = M.pontuar(modelo(), t)
    y = t['agitado_amanha'].to_numpy()
    pred = M.decidir(s)
    vol20 = t['vol20'].fillna(faixas()['mediana_vol20_treino']).to_numpy()
    return {
        'pontuacoes': np.sort(s),
        'vol20': np.sort(vol20),
        'pontuacao_media': float(s.mean()),
        'taxa_agitados': float(y.mean()),
        'fpr': float(((pred == 1) & (y == 0)).sum() / (y == 0).sum()),
        'fnr': float(((pred == 0) & (y == 1)).sum() / (y == 1).sum()),
        'auc_modelo': float(roc_auc_score(y, s)),
        'auc_vol20': float(roc_auc_score(y, vol20)),
        'inicio': t['data'].min(),
        'fim': t['data'].max(),
    }


@st.cache_data
def pontuacoes_teste():
    """Pontuação do modelo e alvo de cada pregão do teste."""
    t = teste()
    return pd.DataFrame({'pontuacao': M.pontuar(modelo(), t), 'agitado': t['agitado_amanha'].to_numpy(),
                         'vol20': t['vol20'].fillna(faixas()['mediana_vol20_treino']).to_numpy()})


@st.cache_data
def decis():
    p = pontuacoes_teste()
    d = p.assign(decil=pd.qcut(p['pontuacao'], 10, labels=range(1, 11)))
    return (d.groupby('decil', observed=True)
             .agg(minimo=('pontuacao', 'min'), maximo=('pontuacao', 'max'), media=('pontuacao', 'mean'),
                  taxa=('agitado', 'mean'), pregoes=('agitado', 'size'))
             .reset_index().assign(decil=lambda x: x['decil'].astype(int)))


@st.cache_data
def desagregado():
    """Tabela da seção 10.1 do notebook, com os limites dos IC separados em colunas."""
    d = pd.read_csv(DADOS / 'desagregado_teste.csv')
    for m in ('AUC', 'FPR', 'FNR'):
        limites = d[f'{m} IC95%'].str.strip('[]').str.split(';', expand=True).astype(float)
        d[f'{m}_lo'], d[f'{m}_hi'] = limites[0], limites[1]
    return d


def percentil(valores_ordenados, x):
    """% dos valores estritamente menores que x."""
    return 100 * np.searchsorted(valores_ordenados, x, side='left') / len(valores_ordenados)
