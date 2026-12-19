"""Gráficos do app (Altair), com cores e linhas de referência iguais em todas as páginas."""
import altair as alt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import formato as F

AZUL = '#1f77b4'        # modelo
CINZA = '#7f7f7f'       # regra só vol20
LARANJA = '#d95f02'     # pregões agitados (resultado real)
AZUL_CLARO = '#a6bddb'  # pregões não agitados
REF = {'color': '#888888', 'strokeWidth': 1, 'strokeDash': [5, 4]}
LARGURA_FAIXA = 0.025


def _config(grafico):
    return (grafico.configure_axis(labelFontSize=14, titleFontSize=15)
                   .configure_legend(labelFontSize=14, titleFontSize=14, orient='top', title=None)
                   .configure_title(fontSize=17, anchor='start'))


def histograma_pontuacao(pontuacoes, agitado, atual, limiar):
    """Distribuição das pontuações do teste por classe, com o pregão atual e o limiar."""
    inicio = min(0.2, np.floor(min(atual, pontuacoes.min()) / LARGURA_FAIXA) * LARGURA_FAIXA)
    bordas = np.arange(inicio, 1 + LARGURA_FAIXA / 2, LARGURA_FAIXA)
    linhas = []
    for valor, nome in ((0, 'Não agitado no dia seguinte'), (1, 'Agitado no dia seguinte')):
        cont, _ = np.histogram(pontuacoes[agitado == valor], bins=bordas)
        pct = 100 * cont / cont.sum()
        for a, b, p in zip(bordas[:-1], bordas[1:], pct):
            linhas.append({'classe': nome, 'ini': a, 'fim': b, 'pct': p,
                           'dica': f'{nome}: {F.pct(p)} dos pregões da classe com pontuação de '
                                   f'{F.num(a, 3)} a {F.num(b, 3)}'})
    d = pd.DataFrame(linhas)
    cores = alt.Scale(domain=['Não agitado no dia seguinte', 'Agitado no dia seguinte'],
                      range=[AZUL_CLARO, LARANJA])
    x = alt.X('ini:Q', title='Pontuação do modelo', scale=alt.Scale(domain=[bordas[0], 1]),
              axis=alt.Axis(format='.1f', labelExpr="replace(datum.label, '.', ',')"))
    barras = alt.Chart(d[d['classe'].str.startswith('Não')]).mark_bar(opacity=0.9).encode(
        x=x, x2='fim:Q', y=alt.Y('pct:Q', title='Pregões da classe (%)'),
        color=alt.Color('classe:N', scale=cores), tooltip=alt.Tooltip('dica:N', title=' '))
    ag = d[d['classe'].str.startswith('Agitado')]
    degraus = pd.concat([ag, ag.tail(1).assign(ini=ag['fim'].iloc[-1])])
    contorno = alt.Chart(degraus).mark_line(interpolate='step-after', strokeWidth=2.5).encode(
        x='ini:Q', y='pct:Q', color=alt.Color('classe:N', scale=cores), tooltip=alt.Tooltip('dica:N', title=' '))
    topo = float(d['pct'].max()) * 1.12
    marcas = pd.DataFrame([{'x': atual, 'texto': f'este pregão: {F.num(atual, 3)}', 'tipo': 'atual'},
                           {'x': limiar, 'texto': f'limiar {F.num(limiar, 1)}', 'tipo': 'limiar'}])
    linha_atual = alt.Chart(marcas[marcas.tipo == 'atual']).mark_rule(color=AZUL, strokeWidth=2.5).encode(x='x:Q')
    linha_limiar = alt.Chart(marcas[marcas.tipo == 'limiar']).mark_rule(**REF).encode(x='x:Q')
    rotulos = alt.Chart(marcas.assign(y=[topo, topo * 0.92])).mark_text(
        align='left', dx=5, fontSize=14, fontWeight='bold').encode(
        x='x:Q', y='y:Q', text='texto:N',
        color=alt.Color('tipo:N', scale=alt.Scale(domain=['atual', 'limiar'], range=[AZUL, '#555555']),
                        legend=None))
    g = (barras + contorno + linha_limiar + linha_atual + rotulos).properties(
        title='Onde a pontuação deste pregão cai no teste', height=340)
    return _config(g)


def curva_roc(y, pontuacao, vol20, auc_modelo, auc_vol20):
    partes = []
    for nome, s in ((f'Modelo (AUC {F.num(auc_modelo, 3)})', pontuacao),
                    (f'Só vol20 (AUC {F.num(auc_vol20, 3)})', vol20)):
        fpr, tpr, _ = roc_curve(y, s)
        partes.append(pd.DataFrame({'serie': nome, 'fpr': fpr, 'tpr': tpr,
                                    'dica': [f'{nome}: falsos positivos {F.fracao(a)}, verdadeiros positivos '
                                             f'{F.fracao(b)}' for a, b in zip(fpr, tpr)]}))
    d = pd.concat(partes)
    eixo = dict(format='.1f', labelExpr="replace(datum.label, '.', ',')")
    linhas = alt.Chart(d).mark_line(strokeWidth=2.5).encode(
        x=alt.X('fpr:Q', title='Taxa de falsos positivos', axis=alt.Axis(**eixo)),
        y=alt.Y('tpr:Q', title='Taxa de verdadeiros positivos', axis=alt.Axis(**eixo)),
        color=alt.Color('serie:N', scale=alt.Scale(domain=list(d['serie'].unique()), range=[AZUL, CINZA])),
        tooltip=alt.Tooltip('dica:N', title=' '))
    acaso = alt.Chart(pd.DataFrame({'fpr': [0, 1], 'tpr': [0, 1]})).mark_line(**REF).encode(x='fpr:Q', y='tpr:Q')
    rotulo = alt.Chart(pd.DataFrame({'fpr': [0.72], 'tpr': [0.62], 't': ['acaso']})).mark_text(
        color='#555555', fontSize=14).encode(x='fpr:Q', y='tpr:Q', text='t:N')
    g = (acaso + rotulo + linhas).properties(title='Curva ROC no teste: modelo e regra só vol20',
                                             height=430, width=430)
    return _config(g)


def decis_calibracao(tabela):
    d = tabela.assign(
        dica_taxa=[f'Decil {k}: {F.fracao(t)} dos pregões foram agitados' for k, t in zip(tabela.decil, tabela.taxa)],
        dica_media=[f'Decil {k}: pontuação média {F.num(m, 3)}' for k, m in zip(tabela.decil, tabela.media)])
    eixo_y = alt.Axis(format='.1f', labelExpr="replace(datum.label, '.', ',')")
    x = alt.X('decil:O', title='Decil da pontuação (1 = menores)', axis=alt.Axis(labelAngle=0))
    serie = alt.Scale(domain=['Fração real de agitados', 'Pontuação média'], range=[LARANJA, AZUL])
    barras = alt.Chart(d.assign(s='Fração real de agitados')).mark_bar(opacity=0.85).encode(
        x=x, y=alt.Y('taxa:Q', title='Valor (0 a 1)', scale=alt.Scale(domain=[0, 1]), axis=eixo_y),
        color=alt.Color('s:N', scale=serie), tooltip=alt.Tooltip('dica_taxa:N', title=' '))
    linha = alt.Chart(d.assign(s='Pontuação média')).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5).encode(
        x=x, y='media:Q', color=alt.Color('s:N', scale=serie), tooltip=alt.Tooltip('dica_media:N', title=' '))
    g = (barras + linha).properties(title='Pontuação média e fração real de agitados, por decil da pontuação',
                                    height=360)
    return _config(g)


def auc_por_grupo(tabela, auc_geral, titulo):
    """AUC de cada grupo como ponto, com o IC 95% como linha."""
    d = tabela.sort_values('AUC', ascending=False).assign(
        dica=lambda x: [f'{g}: AUC {F.num(a, 3)}, IC 95% de {F.num(lo, 3)} a {F.num(hi, 3)}'
                        for g, a, lo, hi in zip(x['grupo'], x['AUC'], x['ic_lo'], x['ic_hi'])])
    ordem = list(d['grupo'])
    lo = np.floor(min(d['ic_lo'].min(), auc_geral) * 20) / 20
    hi = np.ceil(max(d['ic_hi'].max(), auc_geral) * 20) / 20
    eixo = alt.X('ic_lo:Q', title='AUC', scale=alt.Scale(domain=[lo, hi]),
                 axis=alt.Axis(format='.2f', labelExpr="replace(datum.label, '.', ',')"))
    y = alt.Y('grupo:N', sort=ordem, title=None, axis=alt.Axis(labelLimit=320))
    ic = alt.Chart(d).mark_rule(color=AZUL, strokeWidth=2.5).encode(x=eixo, x2='ic_hi:Q', y=y,
                                                                    tooltip=alt.Tooltip('dica:N', title=' '))
    ponto = alt.Chart(d).mark_point(color=AZUL, filled=True, size=110).encode(
        x='AUC:Q', y=y, tooltip=alt.Tooltip('dica:N', title=' '))
    ref = pd.DataFrame({'x': [auc_geral], 't': [f'AUC geral {F.num(auc_geral, 3)}']})
    linha_ref = alt.Chart(ref).mark_rule(**REF).encode(x='x:Q')
    rotulo_ref = alt.Chart(ref).mark_text(align='left', dx=5, dy=-8, fontSize=14, color='#555555',
                                          fontWeight='bold').encode(x='x:Q', y=alt.value(0), text='t:N')
    g = (linha_ref + rotulo_ref + ic + ponto).properties(title=titulo, height=max(160, 46 * len(d)))
    return _config(g)
