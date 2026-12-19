import numpy as np
import pandas as pd
import streamlit as st

import comum as C
import formato as F
import graficos as G
import modelo as M

# Os campos guardam o valor durante a sessão inteira, também ao trocar de página.
PERSISTE = 'session'

# Campos numéricos: (atributo, rótulo, ajuda, mínimo permitido, formato do campo)
CAMPOS = [
    ('ret', 'Retorno do dia (%)', 'fechamento ÷ fechamento anterior − 1', None, '%.2f'),
    ('gap', 'Gap de abertura (%)', 'abertura ÷ fechamento anterior − 1', None, '%.2f'),
    ('intra', 'Da abertura ao fechamento (%)', 'fechamento ÷ abertura − 1', None, '%.2f'),
    ('amp', 'Amplitude (%)', '(máxima − mínima) ÷ fechamento anterior', 0.0, '%.2f'),
    ('vol_rel', 'Volume relativo',
     'volume financeiro ÷ mediana dos 20 pregões anteriores. O valor 1 é um volume comum', 0.0, '%.2f'),
    ('ret_ibov', 'Retorno do Ibovespa (%)', 'retorno do índice no mesmo pregão', None, '%.2f'),
    ('vol5', 'Volatilidade de 5 pregões (%)',
     'média do retorno absoluto nos 5 últimos pregões, incluindo o do dia', 0.0, '%.2f'),
    ('vol20', 'Volatilidade de 20 pregões (%)',
     'média do retorno absoluto nos 20 últimos pregões, incluindo o do dia', 0.0, '%.2f'),
    ('ret5', 'Retorno de 5 pregões (%)', 'soma dos retornos dos 5 últimos pregões', None, '%.2f'),
]
ROTULO_FG = 'Fear & Greed do pregão anterior'
ROTULOS = {a: r for a, r, *_ in CAMPOS} | {'fg_ant': ROTULO_FG}

modelo = C.modelo()
teste = C.teste()
faixas = C.faixas()
ref = C.referencias()
ATIVOS = sorted(teste['ativo'].unique())


def datas_do_ativo(ativo):
    return sorted(teste.loc[teste['ativo'] == ativo, 'data'].dt.strftime('%Y-%m-%d'), reverse=True)


def linha_escolhida():
    t = teste[(teste['ativo'] == st.session_state.ativo)
              & (teste['data'] == pd.Timestamp(st.session_state.pregao))]
    return t.iloc[0]


def preencher():
    linha = linha_escolhida()
    for atributo, *_ in CAMPOS:
        st.session_state[f'v_{atributo}'] = float(linha[atributo])
    st.session_state.sem_fg = bool(pd.isna(linha['fg_ant']))
    st.session_state.v_fg_ant = 50.0 if pd.isna(linha['fg_ant']) else float(linha['fg_ant'])
    st.session_state.v_setor = linha['setor']
    st.session_state.v_dia_semana = linha['dia_semana']


def ao_mudar_ativo():
    st.session_state.pregao = datas_do_ativo(st.session_state.ativo)[0]
    preencher()


if 'ativo' not in st.session_state:
    st.session_state.ativo = ATIVOS[0]
    st.session_state.pregao = datas_do_ativo(ATIVOS[0])[0]
    preencher()

st.title('Previsão de pregão agitado no dia seguinte')
st.caption(f'Modelo da entrega final de IA004 ({C.nome_modelo()}), carregado do arquivo serializado, '
           'sem retreino.')
st.markdown('O modelo estima se o pregão seguinte de uma ação será agitado, isto é, se o retorno do dia '
            'seguinte passará de 2%, para cima ou para baixo. Ele usa só o que se sabe no fechamento do '
            'pregão. O modelo prevê o tamanho do movimento, não a direção, e não serve para recomendar '
            'compra ou venda.')

# 1. Escolha do pregão
st.subheader('1. Escolha um pregão do teste')
with st.container(horizontal=True):
    st.selectbox('Ação', ATIVOS, key='ativo', on_change=ao_mudar_ativo, persist_state=PERSISTE, width=220)
    st.selectbox('Pregão', datas_do_ativo(st.session_state.ativo), key='pregao', on_change=preencher, persist_state=PERSISTE,
                 format_func=F.data, width=220)
st.caption(f'Os 12 campos abaixo são preenchidos com os valores desse pregão, e todos podem ser alterados. '
           f'O teste vai de {F.data(ref["inicio"])} a {F.data(ref["fim"])} e não foi usado no treino.')

# 2. Valores do pregão
st.subheader('2. Valores do pregão')
colunas = st.columns(3)
for i, (atributo, rotulo, ajuda, minimo, formato) in enumerate(CAMPOS):
    colunas[i % 3].number_input(rotulo, min_value=minimo, step=0.1, format=formato, help=ajuda,
                                key=f'v_{atributo}', persist_state=PERSISTE)
col_fg, col_setor, col_dia = st.columns(3)
with col_fg:
    sem_fg = st.checkbox('Sem Fear & Greed', key='sem_fg', persist_state=PERSISTE, help='o índice só existe a partir de 08/10/2018')
    # 2 casas, como os outros campos e o aviso de faixa (4,19 no campo e no aviso)
    st.number_input(ROTULO_FG, min_value=0.0, max_value=100.0, step=1.0, format='%.2f',
                    help='índice de humor do mercado B3 no pregão anterior, de 0 a 100', key='v_fg_ant', disabled=sem_fg,
                    persist_state=PERSISTE)
col_setor.selectbox('Setor', faixas['categorias']['setor'], key='v_setor', help='os 9 setores da B3',
                    persist_state=PERSISTE)
col_dia.selectbox('Dia da semana', C.DIAS_SEMANA, key='v_dia_semana', help='segunda a sexta',
                 persist_state=PERSISTE)

valores = {atributo: st.session_state[f'v_{atributo}'] for atributo, *_ in CAMPOS}
valores['fg_ant'] = np.nan if sem_fg else st.session_state.v_fg_ant
valores['setor'] = st.session_state.v_setor
valores['dia_semana'] = st.session_state.v_dia_semana

for atributo in M.NUMERICOS:
    v = valores[atributo]
    f = faixas['numericos'][atributo]
    if not pd.isna(v) and not (f['p01'] <= v <= f['p99']):
        st.warning(f'{ROTULOS[atributo]} = {F.num(v)} está fora da faixa central do treino '
                   f'(1% a 99% dos pregões: {F.num(f["p01"])} a {F.num(f["p99"])}). '
                   f'O modelo viu poucos pregões com valores assim.', icon=':material/warning:')

# 3. Resultado
linha = linha_escolhida()
pontuacao = float(M.pontuar(modelo, pd.DataFrame([valores]))[0])
agitado = bool(M.decidir([pontuacao])[0])
alterado = not all(
    (pd.isna(valores[a]) and pd.isna(linha[a])) or (valores[a] == linha[a]) for a in M.ATRIBUTOS)

st.subheader('3. Resultado')
# colunas com borda: os quatro cartões ficam com a altura do mais alto
cartoes = iter(st.columns(4, border=True))
with next(cartoes):
    st.metric('Pontuação do modelo', F.num(pontuacao, 3))
    st.caption('Não é probabilidade (veja a nota abaixo dos cartões).')
with next(cartoes):
    p = C.percentil(ref['pontuacoes'], pontuacao)
    st.metric('Posição no teste', F.pct(p))
    st.caption(f'Maior que {F.pct(p)} das pontuações dos pregões do teste.')
with next(cartoes):
    st.metric(f'Decisão no limiar {F.num(M.LIMIAR, 1)}', 'Agitado' if agitado else 'Não agitado')
    st.caption(f'No teste, com esse limiar, o modelo marcou como agitados {F.fracao(ref["fpr"])} dos '
               f'pregões calmos e deixou de marcar {F.fracao(ref["fnr"])} dos agitados.')
with next(cartoes):
    st.metric('Regra só `vol20`', F.pct(valores['vol20'], 2))
    st.caption(f'Maior que {F.pct(C.percentil(ref["vol20"], valores["vol20"]))} dos pregões do teste. '
               f'A regra usa só a volatilidade dos últimos 20 pregões. No teste, ela tem AUC '
               f'{F.num(ref["auc_vol20"], 3)}, e o modelo tem {F.num(ref["auc_modelo"], 3)}.')
st.caption(f'A pontuação não é uma probabilidade. O modelo foi treinado dando o mesmo peso total às duas classes '
           f'(`class_weight = balanced`) e, por isso, dá números mais altos que a frequência real. No teste, a '
           f'pontuação média é {F.num(ref["pontuacao_media"], 3)}, e {F.fracao(ref["taxa_agitados"])} dos pregões '
           f'foram agitados.')

pt = C.pontuacoes_teste()
st.altair_chart(G.histograma_pontuacao(pt['pontuacao'].to_numpy(), pt['agitado'].to_numpy(), pontuacao, M.LIMIAR),
                height=G.ALTURA['histograma'])
st.caption(f'Cada distribuição soma 100%. Os pregões agitados tendem a ter pontuação maior, mas as duas '
           f'distribuições se sobrepõem. Acima do limiar {F.num(M.LIMIAR, 1)} ficam {F.fracao(1 - ref["fnr"])} '
           f'dos agitados e {F.fracao(ref["fpr"])} dos não agitados.')

st.markdown('**O que aconteceu**')
if alterado:
    st.markdown('Os valores foram alterados, então não há resultado real para comparar.')
else:
    real = 'agitado' if linha['agitado_amanha'] == 1 else 'não agitado'
    st.markdown(f'No pregão seguinte ({F.data(linha["data_amanha"])}), o retorno de {linha["ativo"]} foi de '
                f'{F.pct(linha["ret_amanha"], 1, sinal=True)}: {real}.')

st.caption(f'Dados: base pública de cotações diárias de 40 ações da B3, de 31/10/2016 a 30/10/2026 '
           f'({C.URL_BASE}).')
