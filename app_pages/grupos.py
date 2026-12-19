import pandas as pd
import streamlit as st

import comum as C
import formato as F
import graficos as G

d = C.desagregado()
geral = d.query("fator == 'todos'").iloc[0]
tercis = C.faixas()['tercis_vol20_treino']
EXTENSO = {2: 'Dois', 3: 'Três', 4: 'Quatro', 5: 'Cinco', 6: 'Seis'}   # número no início da frase
# rótulo do seletor: (fator no desagregado_teste.csv, nome no título do gráfico, altura de cada grupo em px)
OPCOES = {'Setor': ('setor', 'setor', 52), 'Faixa de vol20': ('faixa vol20', 'faixa de vol20', 52),
          'Ano': ('ano', 'ano', 52),
          'Setor × faixa de vol20': ('setor × faixa vol20', 'setor e faixa de vol20', 36)}

st.title('Desempenho por grupo no teste')
st.caption(f'Leitura descritiva do modelo congelado, uma {C.nome_modelo()}, com o limiar 0,5. Os intervalos são IC 95% por bootstrap de '
           'datas, com 1.000 reamostras, copiados do notebook (seção 10.1).')

escolha = st.segmented_control('Agrupar por', list(OPCOES), default='Setor', required=True, key='agrupar',
                               persist_state='session')
fator, nome, passo = OPCOES[escolha]
t = d[d['fator'] == fator].rename(columns={'AUC_lo': 'ic_lo', 'AUC_hi': 'ic_hi'})

st.altair_chart(G.auc_por_grupo(t, geral['AUC'], f'AUC por {nome} no teste, com IC 95%', passo))
abaixo = int((t['AUC'] < geral['AUC']).sum())
faixa_auc = f'de {F.num(t["AUC"].min(), 3)} a {F.num(t["AUC"].max(), 3)}'
if fator == 'setor':
    st.caption(f'Em {abaixo} dos {len(t)} setores, o AUC dentro do setor fica abaixo do geral. Uma leitura '
               f'possível, não testada, é que boa parte do poder do modelo vem de separar ações e períodos de '
               f'volatilidade alta e baixa, o que a regra só `vol20` já captura.')
elif fator == 'faixa vol20':
    inicio = 'Nas três faixas' if abaixo == len(t) == 3 else f'Em {abaixo} das {len(t)} faixas'
    st.caption(f'{inicio}, o AUC dentro da faixa ({faixa_auc}) '
               f'fica abaixo do geral. As faixas são tercis de `vol20`, com cortes calculados no treino '
               f'({F.pct(tercis[0], 2)} e {F.pct(tercis[1], 2)}).')
elif fator == 'ano':
    anos = t.sort_values('grupo')
    datas = C.teste()['data']
    inicio = 'Nos dois anos' if abaixo == len(t) == 2 else f'Em {abaixo} dos {len(t)} anos'
    valores = ' e '.join(f'{F.num(a, 3)} em {g}' for g, a in zip(anos['grupo'], anos['AUC']))
    taxas = [F.pct(x) for x in anos['% positivos']]
    primeiro = datas[datas.dt.year == datas.dt.year.min()]
    st.caption(f'{inicio}, o AUC dentro do ano ({valores}) fica abaixo do geral. O ano de '
               f'{anos["grupo"].iloc[0]} tem só os pregões de {primeiro.min():%d/%m} a {primeiro.max():%d/%m}, '
               f'e a taxa de agitados passa de {taxas[0]} em {anos["grupo"].iloc[0]} para {taxas[1]} em '
               f'{anos["grupo"].iloc[1]}.')
else:
    com_aviso = int(t['aviso'].notna().sum())
    inicio = f'Nos {len(t)} grupos' if abaixo == len(t) else f'Em {abaixo} dos {len(t)} grupos'
    st.caption(f'{inicio}, o AUC dentro do grupo ({faixa_auc}) fica abaixo do geral. '
               f'{EXTENSO.get(com_aviso, str(com_aviso))} grupos têm menos de 30 linhas em uma das classes. Eles estão '
               f'marcados na coluna Aviso, e os intervalos deles são largos.')

t = t.sort_values('AUC', ascending=False)
tabela = pd.DataFrame({
    'Grupo': t['grupo'],
    'Pregões (linhas)': [F.num(n, 0) for n in t['n']],
    '% positivos': [F.pct(x) for x in t['% positivos']],
    # espaço não separável: a célula não quebra em duas linhas quando os nomes dos grupos são longos
    'AUC [IC 95%]': [f'{F.num(a, 3)}\u00a0[{F.num(lo, 3)};\u00a0{F.num(hi, 3)}]'
                     for a, lo, hi in zip(t['AUC'], t['ic_lo'], t['ic_hi'])],
    'FPR': [F.num(x, 3) for x in t['FPR']],
    'FNR': [F.num(x, 3) for x in t['FNR']],
})
# A coluna Aviso só aparece no agrupamento que tem avisos (no teste, o cruzamento setor × faixa).
if t['aviso'].notna().any():
    tabela['Aviso'] = [a if isinstance(a, str) and a else '—' for a in t['aviso']]
st.table(tabela.set_index('Grupo'))
