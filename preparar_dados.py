"""Gera os dados do dashboard a partir da base pública e do split da entrega parcial.

Entradas:
- `populacao.zip` do repositório público powmarx/probestat-ibov-amostragem (baixado do
  GitHub ou lido de uma cópia local passada como argumento).
- `dados/split_ids.csv`, o split gravado pela entrega parcial de IA004.

Saídas:
- `dados/teste.parquet`: as linhas do teste, com os 12 atributos, a data e o retorno do
  pregão seguinte e o alvo.
- `dados/faixas_treino.json`: mínimo, máximo e percentis 1 e 99 de cada atributo numérico
  no treino, as categorias vistas no treino, a mediana e os tercis de `vol20` no treino.
- `dados/manifesto.json`: SHA-256 das entradas e das saídas e as contagens.

O cálculo do alvo e de `vol5`, `vol20` e `ret5` é o mesmo da seção 1.1 do notebook
`IA004_final_PauloMarques.ipynb`. Uso: `python preparar_dados.py [caminho/populacao.zip]`.
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from modelo import ATRIBUTOS, CATEGORICOS, NUMERICOS

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / 'dados'
URL_POPULACAO = 'https://github.com/powmarx/probestat-ibov-amostragem/raw/main/dados/populacao.zip'

# SHA-256 registrados no model card (seção de reprodutibilidade).
SHA256_POPULACAO_CSV = '944efe618b44f8676d13f18ce0e110bbb0e0f2ef7edad131d6bc2aac434c3042'
SHA256_SPLIT = 'b03538697844b94d84620908428559d817a51ddbde3de140aea1b7d92e780194'

N_TREINO, N_TESTE = 81611, 14919


def sha256_bytes(conteudo):
    return hashlib.sha256(conteudo).hexdigest()


def ler_populacao(origem=None):
    if origem:
        bruto = Path(origem).read_bytes()
    else:
        with urllib.request.urlopen(URL_POPULACAO, timeout=60) as resposta:
            bruto = resposta.read()
    with zipfile.ZipFile(io.BytesIO(bruto)) as arquivo:
        csv = arquivo.read('populacao.csv')
    assert sha256_bytes(csv) == SHA256_POPULACAO_CSV, 'populacao.csv difere da versão registrada no model card'
    return pd.read_csv(io.BytesIO(csv), parse_dates=['data'])


def montar_base(df):
    # Igual ao notebook: atributos móveis por ação, só com o pregão t e os anteriores.
    df = df.sort_values(['ativo', 'data']).reset_index(drop=True)
    g = df.groupby('ativo')
    df['abs_ret'] = df['ret'].abs()
    df['vol5'] = g['abs_ret'].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df['vol20'] = g['abs_ret'].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df['ret5'] = g['ret'].transform(lambda s: s.rolling(5, min_periods=5).sum())
    df['ret_amanha'] = g['ret'].shift(-1)
    df['data_amanha'] = g['data'].shift(-1)     # data do pregão seguinte, só para exibição
    df = df.dropna(subset=['ret_amanha']).copy()
    df['agitado_amanha'] = (df['ret_amanha'].abs() > 2).astype(int)
    return df


def main(origem=None):
    arq_split = DADOS / 'split_ids.csv'
    assert sha256_bytes(arq_split.read_bytes()) == SHA256_SPLIT, 'split_ids.csv difere do gravado pela parcial'
    split = pd.read_csv(arq_split)
    ids_treino = set(split.loc[split['conjunto'] == 'treino', 'id'])
    ids_teste = set(split.loc[split['conjunto'] == 'teste', 'id'])

    df = montar_base(ler_populacao(origem))
    treino = df[df['id'].isin(ids_treino)]
    teste = df[df['id'].isin(ids_teste)].sort_values(['data', 'ativo']).reset_index(drop=True)
    assert (len(treino), len(teste)) == (N_TREINO, N_TESTE), 'contagens diferentes das do notebook'

    colunas = ['id', 'data', 'ativo'] + ATRIBUTOS + ['data_amanha', 'ret_amanha', 'agitado_amanha']
    teste[colunas].to_parquet(DADOS / 'teste.parquet', index=False)

    faixas = {
        'numericos': {c: {'min': float(treino[c].min()), 'max': float(treino[c].max()),
                          'p01': float(treino[c].quantile(0.01)), 'p99': float(treino[c].quantile(0.99))}
                      for c in NUMERICOS},
        'categorias': {c: sorted(treino[c].dropna().unique().tolist()) for c in CATEGORICOS},
        'mediana_vol20_treino': float(treino['vol20'].median()),
        # cortes das faixas de vol20 da seção 10 do notebook (tercis no treino)
        'tercis_vol20_treino': [float(x) for x in treino['vol20'].quantile([1 / 3, 2 / 3])],
    }
    # newline='\n': o mesmo arquivo, byte a byte, no Windows e no Linux.
    (DADOS / 'faixas_treino.json').write_text(json.dumps(faixas, ensure_ascii=False, indent=2),
                                              encoding='utf-8', newline='\n')

    manifesto = {
        'fonte': URL_POPULACAO,
        'sha256_entradas': {'populacao.csv': SHA256_POPULACAO_CSV, 'split_ids.csv': SHA256_SPLIT},
        'linhas': {'treino': len(treino), 'teste': len(teste)},
        'periodo_teste': [f'{teste["data"].min():%Y-%m-%d}', f'{teste["data"].max():%Y-%m-%d}'],
        'sha256_saidas': {nome: sha256_bytes((DADOS / nome).read_bytes())
                          for nome in ('teste.parquet', 'faixas_treino.json')},
    }
    (DADOS / 'manifesto.json').write_text(json.dumps(manifesto, ensure_ascii=False, indent=2),
                                          encoding='utf-8', newline='\n')
    print(json.dumps(manifesto, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
