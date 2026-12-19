import streamlit as st

st.set_page_config(page_title='Pregão agitado no dia seguinte', page_icon=':material/insights:',
                   layout='wide')

# O tema não tem opção para as notas (st.caption), que saem com 0,875 do texto e opacidade 0,6,
# claras demais para tela compartilhada e vídeo. Aqui passam a 0,95 do texto e opacidade 0,85.
st.html('<style>'
        '[data-testid="stCaptionContainer"] { font-size: 0.95rem; opacity: 0.85; }'
        '[data-testid="stCaptionContainer"] * { opacity: 1; }'
        '[data-testid="stCaptionContainer"] p { font-size: inherit; }'
        '[data-testid="stCaptionContainer"] code { font-size: 0.85em; }'
        '</style>')

pagina = st.navigation([
    st.Page('app_pages/prever.py', title='Prever', icon=':material/insights:', default=True),
    st.Page('app_pages/desempenho.py', title='Desempenho no teste', icon=':material/monitoring:'),
    st.Page('app_pages/grupos.py', title='Por grupo', icon=':material/groups:'),
])
st.sidebar.caption('IA004 — Aprendizado de Máquina Supervisionado: Algoritmos e Metodologia (UFRGS). '
                   'Paulo Luis Silva Marques.')
st.sidebar.caption('Notebooks no Colab: '
                   '[entrega final](https://colab.research.google.com/drive/1FhldRFinxegTk4j3N8_wqBadLWbg8deZ) e '
                   '[5 sementes](https://colab.research.google.com/drive/1hhoKoiXJ1p8c3gKwbwYgABDfo3vI581x).')
pagina.run()
