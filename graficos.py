"""Gráficos do app (Altair), com cores e linhas de referência iguais em todas as páginas.

Em gráficos com várias camadas, todas as camadas recebem a mesma escala explícita. Sem isso, o
Vega-Lite junta os domínios das camadas e pode incluir o zero no eixo.
"""
import altair as alt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import formato as F

AZUL = '#1f77b4'        # modelo
CINZA = '#7f7f7f'       # regra só vol20
LARANJA = '#d95f02'     # pregões agitados (resultado real)
AZUL_CLARO = '#a6bddb'  # pregões não agitados
TEXTO_REF = '#555555'
REF = {'color': '#888888', 'strokeWidth': 1, 'strokeDash': [5, 4]}
LARGURA_FAIXA = 0.025
# Altura passada ao st.altair_chart: com largura 'stretch', o Streamlit não usa a altura do spec.
# A curva ROC tem largura fixa ('content') e usa a altura do próprio spec.
ALTURA = {'histograma': 440, 'decis': 470}
VIRGULA = "replace(datum.label, '.', ',')"


def _config(grafico):
    return (grafico.configure_axis(labelFontSize=16, titleFontSize=17)
                   .configure_legend(labelFontSize=16, orient='top', title=None, labelLimit=0)
                   .configure_title(fontSize=19, anchor='start', offset=14))


def _escala(inicio, fim):
    return alt.Scale(domain=[inicio, fim], zero=False, nice=False)


def histograma_pontuacao(pontuacoes, agitado, atual, limiar):
    """Distribuição das pontuações do teste por classe, com o pregão atual e o limiar."""
    inicio = min(0.2, np.floor(min(atual, pontuacoes.min()) / LARGURA_FAIXA) * LARGURA_FAIXA)
    bordas = np.arange(inicio, 1 + LARGURA_FAIXA / 2, LARGURA_FAIXA)
    linhas = []
    for valor, nome in ((0, 'Não agitado no dia seguinte'), (1, 'Agitado no dia seguinte')):
        cont, _ = np.histogram(pontuacoes[agitado == valor], bins=bordas)
        pct = 100 * cont / cont.sum()
        for a, b, p in zip(bordas[:-1], bordas[1:], pct):
            linhas.append({'classe': nome, 'ini': a, 'fim': b, 'pct': p, 'zero': 0.0,
                           'dica': f'{nome}: {F.pct(p)} dos pregões da classe com pontuação de '
                                   f'{F.num(a, 3)} a {F.num(b, 3)}'})
    d = pd.DataFrame(linhas)
    topo = float(np.ceil(d['pct'].max() * 1.3 / 2) * 2)
    ex, ey = _escala(bordas[0], 1), _escala(0, topo)
    marcas_x = [round(v, 1) for v in np.arange(np.ceil(bordas[0] * 10) / 10, 1.0001, 0.1)]
    x = alt.X('ini:Q', title='Pontuação do modelo', scale=ex,
              axis=alt.Axis(values=marcas_x, format='.1f', labelExpr=VIRGULA))
    y = alt.Y('pct:Q', title='Pregões da classe (%)', scale=ey, axis=alt.Axis(labelExpr=VIRGULA))
    cores = alt.Color('classe:N', scale=alt.Scale(domain=['Não agitado no dia seguinte', 'Agitado no dia seguinte'],
                                                   range=[AZUL_CLARO, LARANJA]))
    dica = alt.Tooltip('dica:N', title=' ')
    barras = alt.Chart(d[d['classe'].str.startswith('Não')]).mark_bar(opacity=0.9).encode(
        x=x, x2='fim:Q', y=y, y2='zero:Q', color=cores, tooltip=dica)
    ag = d[d['classe'].str.startswith('Agitado')]
    degraus = pd.concat([ag, ag.tail(1).assign(ini=ag['fim'].iloc[-1])])
    contorno = alt.Chart(degraus).mark_line(interpolate='step-after', strokeWidth=2.5).encode(
        x=x, y=y, color=cores, tooltip=dica)

    def linha_vertical(valor, estilo):
        return alt.Chart(pd.DataFrame({'x': [valor]})).mark_rule(**estilo).encode(
            x=alt.X('x:Q', scale=ex))

    def rotulo(valor, texto, altura, cor, alinhamento):
        return alt.Chart(pd.DataFrame({'x': [valor], 'y': [altura], 't': [texto]})).mark_text(
            align=alinhamento, dx=6 if alinhamento == 'left' else -6, fontSize=16, fontWeight='bold',
            color=cor).encode(x=alt.X('x:Q', scale=ex), y=alt.Y('y:Q', scale=ey), text='t:N')

    # Cada rótulo fica do lado oposto ao da outra linha, para não cruzar com ela.
    if atual < limiar:
        lado_atual, lado_limiar = 'right', 'left'
    else:
        lado_atual, lado_limiar = ('left' if atual < 0.8 else 'right'), 'right'
    g = (barras + contorno
         + linha_vertical(limiar, REF) + linha_vertical(atual, {'color': AZUL, 'strokeWidth': 2.5})
         + rotulo(limiar, f'limiar {F.num(limiar, 1)}', topo * 0.84, TEXTO_REF, lado_limiar)
         + rotulo(atual, f'este pregão: {F.num(atual, 3)}', topo * 0.95, AZUL, lado_atual)
         ).properties(title='Onde a pontuação deste pregão cai no teste', height=320)
    return _config(g)


def curva_roc(y, pontuacao, vol20, auc_modelo, auc_vol20, nome_modelo='Modelo'):
    nomes = [f'Só vol20 (AUC {F.num(auc_vol20, 3)})', f'{nome_modelo} (AUC {F.num(auc_modelo, 3)})']
    e = _escala(0, 1)
    eixo = alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1], format='.1f', labelExpr=VIRGULA)
    cor = alt.Color('serie:N', scale=alt.Scale(domain=list(reversed(nomes)), range=[AZUL, CINZA]),
                    # uma série por linha: lado a lado, a legenda passa da largura do gráfico
                    legend=alt.Legend(columns=1))
    camadas = []
    # vol20 primeiro e o modelo por cima: as curvas quase coincidem
    for nome, s, largura in ((nomes[0], vol20, 3.5), (nomes[1], pontuacao, 2.5)):
        fpr, tpr, _ = roc_curve(y, s)
        d = pd.DataFrame({'serie': nome, 'fpr': fpr, 'tpr': tpr,
                          'dica': [f'{nome}: falsos positivos {F.fracao(a)}, verdadeiros positivos '
                                   f'{F.fracao(b)}' for a, b in zip(fpr, tpr)]})
        camadas.append(alt.Chart(d).mark_line(strokeWidth=largura).encode(
            x=alt.X('fpr:Q', title='Taxa de falsos positivos', scale=e, axis=eixo),
            y=alt.Y('tpr:Q', title='Taxa de verdadeiros positivos', scale=e, axis=eixo),
            color=cor, tooltip=alt.Tooltip('dica:N', title=' ')))
    acaso = alt.Chart(pd.DataFrame({'fpr': [0, 1], 'tpr': [0, 1]})).mark_line(**REF).encode(
        x=alt.X('fpr:Q', scale=e), y=alt.Y('tpr:Q', scale=e))
    rotulo = alt.Chart(pd.DataFrame({'fpr': [0.62], 'tpr': [0.55], 't': ['acaso']})).mark_text(
        color=TEXTO_REF, fontSize=16, align='left').encode(
        x=alt.X('fpr:Q', scale=e), y=alt.Y('tpr:Q', scale=e), text='t:N')
    g = (acaso + rotulo + camadas[0] + camadas[1]).properties(
        title='Curva ROC no teste: modelo e regra só vol20', height=460, width=460)
    return _config(g)


def decis_calibracao(tabela):
    d = tabela.assign(
        dica_taxa=[f'Decil {k}: {F.fracao(t)} dos pregões foram agitados' for k, t in zip(tabela.decil, tabela.taxa)],
        dica_media=[f'Decil {k}: pontuação média {F.num(m, 3)}' for k, m in zip(tabela.decil, tabela.media)])
    ey = _escala(0, 1)
    eixo_y = alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1], format='.1f', labelExpr=VIRGULA)
    x = alt.X('decil:O', title='Decil da pontuação (1 = menores)', axis=alt.Axis(labelAngle=0),
              scale=alt.Scale(paddingInner=0.3, paddingOuter=0.2))
    serie = alt.Scale(domain=['Fração real de agitados', 'Pontuação média'], range=[LARANJA, AZUL])
    barras = alt.Chart(d.assign(s='Fração real de agitados')).mark_bar(opacity=0.85).encode(
        x=x, y=alt.Y('taxa:Q', title='Valor (0 a 1)', scale=ey, axis=eixo_y),
        color=alt.Color('s:N', scale=serie), tooltip=alt.Tooltip('dica_taxa:N', title=' '))
    linha = alt.Chart(d.assign(s='Pontuação média')).mark_line(
        point=alt.OverlayMarkDef(size=80, filled=True), strokeWidth=2.5).encode(
        x=x, y=alt.Y('media:Q', scale=ey), color=alt.Color('s:N', scale=serie),
        tooltip=alt.Tooltip('dica_media:N', title=' '))
    g = (barras + linha).properties(title='Pontuação média e fração real de agitados, por decil da pontuação',
                                    height=380)
    return _config(g)


def auc_por_grupo(tabela, auc_geral, titulo):
    """AUC de cada grupo como ponto, com o IC 95% como linha."""
    d = tabela.sort_values('AUC', ascending=False).assign(
        dica=lambda x: [f'{g}: AUC {F.num(a, 3)}, IC 95% de {F.num(lo, 3)} a {F.num(hi, 3)}'
                        for g, a, lo, hi in zip(x['grupo'], x['AUC'], x['ic_lo'], x['ic_hi'])])
    lo = float(np.floor(min(d['ic_lo'].min(), auc_geral) * 20) / 20)
    hi = float(np.ceil(max(d['ic_hi'].max(), auc_geral) * 20) / 20)
    ex = _escala(lo, hi)
    eixo = alt.Axis(values=[round(v, 2) for v in np.arange(lo, hi + 0.001, 0.05)], format='.2f',
                    labelExpr=VIRGULA)
    y = alt.Y('grupo:N', sort=list(d['grupo']), title=None, axis=alt.Axis(labelLimit=320, labelFontSize=16))
    dica = alt.Tooltip('dica:N', title=' ')
    ic = alt.Chart(d).mark_rule(color=AZUL, strokeWidth=3).encode(
        x=alt.X('ic_lo:Q', title='AUC', scale=ex, axis=eixo), x2='ic_hi:Q', y=y, tooltip=dica)
    ponto = alt.Chart(d).mark_point(color=AZUL, filled=True, size=130, opacity=1).encode(
        x=alt.X('AUC:Q', scale=ex), y=y, tooltip=dica)
    ref = pd.DataFrame({'x': [auc_geral], 't': [f'AUC geral {F.num(auc_geral, 3)}']})
    linha_ref = alt.Chart(ref).mark_rule(**REF).encode(x=alt.X('x:Q', scale=ex))
    rotulo_ref = alt.Chart(ref).mark_text(align='right', baseline='bottom', dx=-6, dy=-4, fontSize=16,
                                          color=TEXTO_REF, fontWeight='bold').encode(
        x=alt.X('x:Q', scale=ex), y=alt.value(0), text='t:N')
    g = (linha_ref + rotulo_ref + ic + ponto).properties(title=titulo, height=alt.Step(52))
    return _config(g)
