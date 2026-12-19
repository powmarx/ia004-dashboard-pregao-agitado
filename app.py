import streamlit as st

st.set_page_config(page_title='Pregão agitado no dia seguinte', page_icon=':material/insights:',
                   layout='wide')

pagina = st.navigation([
    st.Page('app_pages/prever.py', title='Prever', icon=':material/insights:', default=True),
    st.Page('app_pages/desempenho.py', title='Desempenho no teste', icon=':material/monitoring:'),
    st.Page('app_pages/grupos.py', title='Por grupo', icon=':material/groups:'),
])
st.sidebar.caption('IA004 — Aprendizado de Máquina Supervisionado: Algoritmos e Metodologia (UFRGS). '
                   'Paulo Luis Silva Marques.')
pagina.run()
