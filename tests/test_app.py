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
    assert set(m) == {'Pontuação do modelo', 'Posição no teste', 'Decisão no limiar 0,5',
                      'Regra só `vol20`'}
    assert 'No pregão seguinte (30/10/2026), o retorno de ABEV3 foi de' in textos(at)
    assert 'Não é probabilidade (veja a nota abaixo dos cartões).' in textos(at)
    assert at.number_input(key='v_fg_ant').label == 'Fear & Greed do pregão anterior'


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
    assert m['Posição no teste'] == '85,7%'
    assert 'Maior que 85,7% das pontuações dos pregões do teste.' in textos(at)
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


def test_grafico_e_legenda_da_pontuacao():
    at = abrir()
    assert len(at.get('vega_lite_chart')) == 1
    assert 'Acima do limiar 0,5 ficam 48,1% dos agitados e 25,3% dos não agitados.' in textos(at)


def test_escolha_persiste_ao_trocar_de_pagina():
    at = abrir()
    at.selectbox(key='ativo').set_value('VALE3').run()
    at.switch_page('app_pages/desempenho.py').run()
    at.switch_page('app_pages/prever.py').run()
    assert not at.exception
    assert at.selectbox(key='ativo').value == 'VALE3'


def test_pagina_desempenho():
    at = abrir()
    at.switch_page('app_pages/desempenho.py').run()
    assert not at.exception
    m = metricas(at)
    assert m == {'AUC do modelo': '0,663', 'AUC da regra só `vol20`': '0,660', 'Pregões agitados no teste': '31,4%'}
    t = textos(at)
    for trecho in ['Avaliação única do modelo congelado, uma Regressão Logística, nas 14.919 linhas do teste '
                   '(cada linha é o pregão de uma ação), em 373 pregões de 07/05/2025 a 29/10/2026.',
                   'IC 95% de 0,650 a 0,676, por bootstrap de datas', '4.679 de 14.919 linhas.',
                   'Em todos os decis, a pontuação média fica acima da fração real de agitados']:
        assert trecho in t
    assert len(at.get('vega_lite_chart')) == 2
    # matriz de confusão: FPR 0,253 e FNR 0,519 do card, contagens do predict() do modelo
    matriz = at.table[0].value
    assert matriz.loc['Não agitado'].tolist() == ['7.652', '2.588', '10.240']
    assert matriz.loc['Agitado'].tolist() == ['2.427', '2.252', '4.679']
    assert ('o modelo marca como agitados 25,3% dos pregões calmos (2.588 de 10.240) e deixa de marcar 51,9% '
            'dos agitados (2.427 de 4.679). A acurácia é de 66,4%, abaixo dos 68,6% de quem responde sempre '
            '"não agitado".') in t
    tabela = at.table[1].value
    assert len(tabela) == 10 and tabela['Linhas'].map(lambda x: int(x.replace('.', ''))).sum() == 14919
    assert tabela.loc['9', 'Pontuação média'] == '0,602' and tabela.loc['9', '% real de agitados'] == '44,2%'


def test_pagina_por_grupo_setor_e_faixa():
    at = abrir()
    at.switch_page('app_pages/grupos.py').run()
    assert not at.exception
    assert 'Em 7 dos 9 setores, o AUC dentro do setor fica abaixo do geral.' in textos(at)
    assert 'Leitura descritiva do modelo congelado, uma Regressão Logística, com o limiar 0,5.' in textos(at)
    assert len(at.table[0].value) == 9
    assert at.table[0].value.loc['Bens Industriais', 'AUC [IC 95%]'] == '0,565\u00a0[0,518;\u00a00,611]'
    at.get('button_group')[0].set_value('Faixa de vol20').run()
    assert not at.exception
    t = textos(at)
    assert 'Nas três faixas, o AUC dentro da faixa (de 0,572 a 0,590) fica abaixo do geral.' in t
    assert 'cortes calculados no treino (1,41% e 2,00%)' in t
    assert list(at.table[0].value.index) == ['alta', 'baixa', 'média']
    assert 'Aviso' not in at.table[0].value.columns


def test_pagina_por_grupo_ano_e_cruzamento():
    at = abrir()
    at.switch_page('app_pages/grupos.py').run()
    at.get('button_group')[0].set_value('Ano').run()
    assert not at.exception
    assert ('Nos dois anos, o AUC dentro do ano (0,654 em 2025 e 0,646 em 2026) fica abaixo do geral. O ano de '
            '2025 tem só os pregões de 07/05 a 30/12, e a taxa de agitados passa de 24,7% em 2025 para 36,7% '
            'em 2026.') in textos(at)
    assert 'Aviso' not in at.table[0].value.columns
    at.get('button_group')[0].set_value('Setor × faixa de vol20').run()
    assert not at.exception
    assert ('Nos 27 grupos, o AUC dentro do grupo (de 0,406 a 0,639) fica abaixo do geral. Quatro grupos têm '
            'menos de 30 linhas em uma das classes.') in textos(at)
    tabela = at.table[0].value
    assert len(tabela) == 27 and (tabela['Aviso'] != '—').sum() == 4
    assert tabela.loc['Saúde × baixa', 'Aviso'] == 'n pequeno (< 30 em uma classe)'


def test_sem_fear_greed():
    at = abrir()
    at.checkbox(key='sem_fg').check().run()
    assert not at.exception
    assert at.number_input(key='v_fg_ant').disabled
    assert 'Os valores foram alterados' in textos(at)
