"""Carregamento e uso do modelo serializado da entrega final de IA004.

O modelo é o pipeline congelado do notebook `IA004_final_PauloMarques.ipynb`
(pré-processador, seletor por importância de Random Forest com k = 12 e Regressão
Logística), gravado com `joblib` e usado aqui sem nenhum retreino.
"""
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
ARQ_MODELO = RAIZ / 'modelo' / 'IA004_modelo_final_PauloMarques.joblib'
SHA256_MODELO = '5115a968560ec83ca1cb78b591eaf53a8281a6a2bb257884b73ee756abeed767'

NUMERICOS = ['ret', 'gap', 'intra', 'amp', 'vol_rel', 'ret_ibov', 'fg_ant', 'vol5', 'vol20', 'ret5']
CATEGORICOS = ['setor', 'dia_semana']
ATRIBUTOS = NUMERICOS + CATEGORICOS
LIMIAR = 0.5   # limiar padrão do predict(), o mesmo do notebook e do card


def _pontua_rf(X, y):
    """Substitui a função de pontuação do seletor, definida dentro do notebook.

    O pickle guarda só a referência `__main__.pontua_rf`. Na predição, o seletor usa as
    pontuações já gravadas (`scores_`) e não chama esta função. Ela existe só para o
    `joblib.load` encontrar o nome.
    """
    raise RuntimeError('pontua_rf só é usada no treino do seletor, que não acontece aqui.')


def sha256(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def carregar_modelo(caminho=ARQ_MODELO):
    principal = sys.modules['__main__']
    if not hasattr(principal, 'pontua_rf'):
        principal.pontua_rf = _pontua_rf
    return joblib.load(caminho)


def pontuar(modelo, X):
    """Pontuação do modelo (saída de predict_proba para a classe 'agitado')."""
    return modelo.predict_proba(pd.DataFrame(X)[ATRIBUTOS])[:, 1]


def decidir(pontuacao):
    """Decisão no limiar 0,5 (1 = agitado), igual ao predict() do modelo."""
    return (np.asarray(pontuacao) > LIMIAR).astype(int)
