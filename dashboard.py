import streamlit as st
import pandas as pd
import os

st.title('Industrial Product Quality Dashboard')

st.subheader('Defect Logs')

if os.path.exists('defect_log.csv'):
    df = pd.read_csv('defect_log.csv')
    st.dataframe(df)

st.subheader('Detected Defect Images')

if os.path.exists('defects'):
    files = os.listdir('defects')

    for file in files:
        st.image(os.path.join('defects', file), caption=file)
