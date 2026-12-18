"""Formatação brasileira de todos os números e datas mostrados no app."""
import math

import pandas as pd

MENOS = '\u2212'   # sinal de menos tipográfico


def num(x, casas=2, sinal=False):
    """Número com vírgula decimal, ponto de milhar e menos tipográfico."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '—'
    texto = f'{abs(x):,.{casas}f}'.replace(',', '_').replace('.', ',').replace('_', '.')
    if round(x, casas) < 0:
        return MENOS + texto
    return ('+' + texto) if (sinal and round(x, casas) > 0) else texto


def pct(x, casas=1, sinal=False):
    """Valor já em pontos percentuais (por exemplo 31.4 → '31,4%')."""
    return num(x, casas, sinal) + '%'


def fracao(x, casas=1):
    """Fração entre 0 e 1 mostrada em % (por exemplo 0.314 → '31,4%')."""
    return pct(100 * x, casas)


def data(d):
    return f'{pd.Timestamp(d):%d/%m/%Y}'
