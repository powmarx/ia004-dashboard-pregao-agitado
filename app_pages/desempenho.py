import pandas as pd
import streamlit as st

import comum as C
import formato as F
import graficos as G

ref = C.referencias()
p = C.pontuacoes_teste()
geral = C.desagregado().query("fator == 'todos'").iloc[0]
decis = C.decis()

st.title('Desempenho no teste')
st.caption(f'Avaliação única do modelo congelado, uma {C.nome_modelo()}, nas {F.num(len(p), 0)} linhas do teste '
           f'(cada linha é o pregão de uma ação), em {F.num(C.teste()["data"].nunique(), 0)} pregões de '
           f'{F.data(ref["inicio"])} a {F.data(ref["fim"])}. Nada nesta página escolhe ou ajusta o modelo.')

# colunas com borda: os três cartões ficam com a altura do mais alto
cartoes = iter(st.columns(3, border=True))
with next(cartoes):
    st.metric('AUC do modelo', F.num(geral['AUC'], 3))
    st.caption(f'IC 95% de {F.num(geral["AUC_lo"], 3)} a {F.num(geral["AUC_hi"], 3)}, por bootstrap de '
               f'datas (notebook, seção 10).')
with next(cartoes):
    st.metric('AUC da regra só `vol20`', F.num(ref['auc_vol20'], 3))
    st.caption('Sem IC. A regra não usa modelo.')
with next(cartoes):
    st.metric('Pregões agitados no teste', F.fracao(ref['taxa_agitados']))
    st.caption(f'{F.num(int(p["agitado"].sum()), 0)} de {F.num(len(p), 0)} linhas.')

# A ROC ocupa 3/5 da largura, com a leitura ao lado: em largura total ela ficaria achatada.
col_roc, col_texto = st.columns([3, 2], gap='large', vertical_alignment='center')
with col_roc:
    st.altair_chart(G.curva_roc(p['agitado'], p['pontuacao'], p['vol20'], ref['auc_modelo'], ref['auc_vol20'],
                                C.nome_modelo()),
                    height=G.ALTURA['roc'])
with col_texto:
    st.caption('As duas curvas quase se sobrepõem. Para este alvo, a volatilidade dos últimos 20 pregões já '
               'concentra quase todo o sinal que o modelo captura.')

st.altair_chart(G.decis_calibracao(decis), height=G.ALTURA['decis'])
acima = int((decis['media'] > decis['taxa']).sum())
quantos = 'todos os' if acima == len(decis) else f'{acima} dos {len(decis)}'
st.caption(f'Em {quantos} decis, a pontuação média fica acima da fração real de agitados, mas as duas crescem '
           f'juntas. O modelo ordena bem os pregões, por isso a AUC não sofre, mas o valor da pontuação não deve '
           f'ser lido como probabilidade. Este gráfico descreve o teste e não serve para traduzir a pontuação de '
           f'novos pregões.')
st.table(pd.DataFrame({
    'Decil': decis['decil'].astype(str),
    'Faixa de pontuação': [f'{F.num(a, 3)} a {F.num(b, 3)}' for a, b in zip(decis['minimo'], decis['maximo'])],
    'Pontuação média': [F.num(m, 3) for m in decis['media']],
    '% real de agitados': [F.fracao(t) for t in decis['taxa']],
    'Linhas': [F.num(n, 0) for n in decis['pregoes']],
}).set_index('Decil'))
