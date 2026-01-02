
import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

st.header("Full Regression Model")
test_size = st.slider("Test Size", 0.1, 0.5, 0.2)

X = np.array([[1],[2],[3],[4],[5],[6]])
y = np.array([2,4,6,8,10,12])

if st.button("Train Model"):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    st.write("Coefficient:", model.coef_[0])
    st.write("MSE:", mse)
