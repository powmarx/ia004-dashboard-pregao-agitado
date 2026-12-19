import pandas as pd
import streamlit as st

import comum as C
import formato as F
import graficos as G

d = C.desagregado()
geral = d.query("fator == 'todos'").iloc[0]
tercis = C.faixas()['tercis_vol20_treino']
OPCOES = {'Setor': ('setor', 'setor'), 'Faixa de vol20': ('faixa vol20', 'faixa de vol20')}

st.title('Desempenho por grupo no teste')
st.caption(f'Leitura descritiva do modelo congelado, uma {C.nome_modelo()}, com o limiar 0,5. Os intervalos são IC 95% por bootstrap de '
           'datas, com 1.000 reamostras, copiados do notebook (seção 10.1).')

escolha = st.segmented_control('Agrupar por', list(OPCOES), default='Setor', required=True, key='agrupar',
                               persist_state='session')
fator, nome = OPCOES[escolha]
t = d[d['fator'] == fator].rename(columns={'AUC_lo': 'ic_lo', 'AUC_hi': 'ic_hi'})

st.altair_chart(G.auc_por_grupo(t, geral['AUC'], f'AUC por {nome} no teste, com IC 95%'))
abaixo = int((t['AUC'] < geral['AUC']).sum())
if fator == 'setor':
    st.caption(f'Em {abaixo} dos {len(t)} setores, o AUC dentro do setor fica abaixo do geral. Uma leitura '
               f'possível, não testada, é que boa parte do poder do modelo vem de separar ações e períodos de '
               f'volatilidade alta e baixa, o que a regra só `vol20` já captura.')
else:
    inicio = 'Nas três faixas' if abaixo == len(t) == 3 else f'Em {abaixo} das {len(t)} faixas'
    st.caption(f'{inicio}, o AUC dentro da faixa (de {F.num(t["AUC"].min(), 3)} a {F.num(t["AUC"].max(), 3)}) '
               f'fica abaixo do geral. As faixas são tercis de `vol20`, com cortes calculados no treino '
               f'({F.pct(tercis[0], 2)} e {F.pct(tercis[1], 2)}).')

t = t.sort_values('AUC', ascending=False)
st.table(pd.DataFrame({
    'Grupo': t['grupo'],
    'Pregões (linhas)': [F.num(n, 0) for n in t['n']],
    '% positivos': [F.pct(x) for x in t['% positivos']],
    'AUC [IC 95%]': [f'{F.num(a, 3)} [{F.num(lo, 3)}; {F.num(hi, 3)}]'
                     for a, lo, hi in zip(t['AUC'], t['ic_lo'], t['ic_hi'])],
    'FPR': [F.num(x, 3) for x in t['FPR']],
    'FNR': [F.num(x, 3) for x in t['FNR']],
    'Aviso': [a if isinstance(a, str) and a else '—' for a in t['aviso']],
}).set_index('Grupo'))
