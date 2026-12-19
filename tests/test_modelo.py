"""Testes do modelo serializado e dos dados do dashboard.

Os valores esperados são os do notebook `IA004_final_PauloMarques.ipynb` (seção 6.1) e do
model card.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import modelo as M

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / 'dados'
ENTREGA = RAIZ.parent      # pasta da disciplina, existe só na máquina do autor


@pytest.fixture(scope='module')
def modelo_carregado():
    return M.carregar_modelo()


@pytest.fixture(scope='module')
def teste():
    return pd.read_parquet(DADOS / 'teste.parquet')


def test_sha_do_modelo_igual_ao_entregue():
    assert M.sha256(M.ARQ_MODELO) == M.SHA256_MODELO
    entregue = ENTREGA / 'IA004_modelo_final_PauloMarques.joblib'
    if entregue.exists():
        assert M.sha256(entregue) == M.SHA256_MODELO


def test_desagregado_igual_ao_do_notebook():
    entregue = ENTREGA / 'desagregado_teste.csv'
    if not entregue.exists():
        pytest.skip('arquivo entregue fora do repositório')
    assert M.sha256(DADOS / 'desagregado_teste.csv') == M.sha256(entregue)


def test_configuracao_do_modelo_congelado(modelo_carregado):
    assert [nome for nome, _ in modelo_carregado.steps] == ['pre', 'selector', 'clf']
    assert modelo_carregado.named_steps['selector'].k == 12
    assert modelo_carregado.named_steps['clf'].C == pytest.approx(0.014271483774997191)
    assert modelo_carregado.named_steps['clf'].class_weight == 'balanced'
    assert list(modelo_carregado.feature_names_in_) == M.ATRIBUTOS


def test_nome_do_modelo_vem_do_arquivo(modelo_carregado):
    assert type(modelo_carregado.named_steps['clf']).__name__ == 'LogisticRegression'


def test_contagens_do_teste(teste):
    assert len(teste) == 14919
    assert teste['data'].nunique() == 373
    assert round(teste['agitado_amanha'].mean(), 3) == 0.314


def test_auc_do_teste_igual_ao_notebook(modelo_carregado, teste):
    s = M.pontuar(modelo_carregado, teste)
    assert round(roc_auc_score(teste['agitado_amanha'], s), 4) == 0.6632


def test_decisao_igual_ao_predict_e_erros_do_card(modelo_carregado, teste):
    s = M.pontuar(modelo_carregado, teste)
    pred = M.decidir(s)
    assert np.array_equal(pred, modelo_carregado.predict(teste[M.ATRIBUTOS]))
    y = teste['agitado_amanha'].to_numpy()
    fpr = ((pred == 1) & (y == 0)).sum() / (y == 0).sum()
    fnr = ((pred == 0) & (y == 1)).sum() / (y == 1).sum()
    assert (round(fpr, 3), round(fnr, 3)) == (0.253, 0.519)


def test_regra_so_vol20(teste):
    faixas = json.loads((DADOS / 'faixas_treino.json').read_text(encoding='utf-8'))
    vol20 = teste['vol20'].fillna(faixas['mediana_vol20_treino'])
    assert round(roc_auc_score(teste['agitado_amanha'], vol20), 3) == 0.660


def test_manifesto_confere_com_os_arquivos():
    manifesto = json.loads((DADOS / 'manifesto.json').read_text(encoding='utf-8'))
    for nome, sha in manifesto['sha256_saidas'].items():
        assert M.sha256(DADOS / nome) == sha
    assert manifesto['linhas'] == {'treino': 81611, 'teste': 14919}


def test_fear_greed_ausente_nao_quebra_a_predicao(modelo_carregado, teste):
    linha = teste[M.ATRIBUTOS].iloc[[0]].copy()
    linha['fg_ant'] = np.nan
    s = M.pontuar(modelo_carregado, linha)
    assert 0 < s[0] < 1
