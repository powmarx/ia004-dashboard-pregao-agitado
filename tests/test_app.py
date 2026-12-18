"""Testes da página "Prever" com o AppTest (sem navegador)."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import formato as F

APP = str(Path(__file__).resolve().parents[1] / 'app.py')
TESTE = pd.read_parquet(Path(__file__).resolve().parents[1] / 'dados' / 'teste.parquet')


def abrir():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def metricas(at):
    return {m.label: m.value for m in at.metric}


def textos(at):
    return ' '.join(x.value for x in list(at.markdown) + list(at.caption) + list(at.warning))


def test_abre_com_o_pregao_mais_recente_da_primeira_acao():
    at = abrir()
    assert at.title[0].value == 'Previsão de pregão agitado no dia seguinte'
    assert at.selectbox(key='ativo').value == 'ABEV3'
    assert at.selectbox(key='pregao').value == '2026-10-29'
    m = metricas(at)
    assert set(m) == {'Pontuação do modelo', 'Posição entre os pregões do teste', 'Decisão no limiar 0,5',
                      'Regra só `vol20`'}
    assert 'No pregão seguinte (30/10/2026), o retorno de ABEV3 foi de' in textos(at)


def test_numeros_de_referencia_dos_textos():
    t = textos(abrir())
    for trecho in ['a pontuação média é 0,466, e 31,4% dos pregões foram agitados',
                   'marcou como agitados 25,3% dos pregões calmos e deixou de marcar 51,9% dos agitados',
                   'ela tem AUC 0,660, e o modelo tem 0,663',
                   'O teste vai de 07/05/2025 a 29/10/2026']:
        assert trecho in t


def test_exemplo_abev3_26_10_2026():
    at = abrir()
    at.selectbox(key='pregao').set_value('2026-10-26').run()
    assert not at.exception
    m = metricas(at)
    assert m['Pontuação do modelo'] == '0,606'
    assert m['Posição entre os pregões do teste'] == '85,7%'
    assert m['Decisão no limiar 0,5'] == 'Agitado'
    linha = TESTE[(TESTE['ativo'] == 'ABEV3') & (TESTE['data'] == '2026-10-26')].iloc[0]
    assert (f'No pregão seguinte ({F.data(linha["data_amanha"])}), o retorno de ABEV3 foi de '
            f'{F.pct(linha["ret_amanha"], 1, sinal=True)}: não agitado.') in textos(at)


@pytest.mark.parametrize('ativo', sorted(TESTE['ativo'].unique()))
def test_cada_acao_preenche_e_pontua(ativo):
    at = abrir()
    at.selectbox(key='ativo').set_value(ativo).run()
    assert not at.exception
    linha = TESTE[TESTE['ativo'] == ativo].sort_values('data').iloc[-1]
    assert at.selectbox(key='pregao').value == f'{linha["data"]:%Y-%m-%d}'
    assert at.number_input(key='v_vol20').value == pytest.approx(linha['vol20'])
    assert at.selectbox(key='v_setor').value == linha['setor']
    assert 'No pregão seguinte' in textos(at)


def test_valor_alterado_fora_da_faixa_avisa_e_nao_compara():
    at = abrir()
    at.number_input(key='v_ret').set_value(20.0).run()
    assert not at.exception
    t = textos(at)
    assert 'Retorno do dia (%) = 20,00 está fora da faixa central do treino' in t
    assert 'Os valores foram alterados, então não há resultado real para comparar.' in t


def test_sem_fear_greed():
    at = abrir()
    at.checkbox(key='sem_fg').check().run()
    assert not at.exception
    assert at.number_input(key='v_fg_ant').disabled
    assert 'Os valores foram alterados' in textos(at)
