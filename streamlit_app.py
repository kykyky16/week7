import streamlit as st

main_page = st.Page("app.py", title="Chat")

pg = st.navigation([main_page])
pg.run()