
import streamlit as st
st.header("Debug Lab")
st.code("model.fit(X, y)\npreds = model.predict(X)")
st.write("Identify why this causes incorrect evaluation.")
