"""O modelo carrega dentro do executor de scripts do Streamlit.

No Streamlit, o script do app não é o módulo `__main__` do processo. O teste roda um script
mínimo no `AppTest` e confere que o carregamento com a função substituta funciona ali.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[1]

SCRIPT = f'''
import sys
sys.path.insert(0, {str(RAIZ)!r})
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score
import modelo as M

m = M.carregar_modelo()
t = pd.read_parquet(M.RAIZ / 'dados' / 'teste.parquet')
st.text(f"{{roc_auc_score(t['agitado_amanha'], M.pontuar(m, t)):.4f}}")
'''


def test_modelo_carrega_no_streamlit():
    at = AppTest.from_string(SCRIPT, default_timeout=60).run()
    assert not at.exception
    assert at.text[0].value == '0.6632'
