
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.header("Concept Simulator")
lr = st.slider("Learning Rate", 0.001, 0.5, 0.1)
epochs = st.slider("Epochs", 1, 50, 10)

X = np.array([1, 2, 3, 4])
y = np.array([2, 4, 6, 8])

w = 0.0
losses = []

if st.button("Run Simulation"):
    for _ in range(epochs):
        y_pred = w * X
        loss = np.mean((y_pred - y) ** 2)
        grad = 2 * np.mean((y_pred - y) * X)
        w -= lr * grad
        losses.append(loss)

    st.write(f"Final Weight: {w:.2f}")
    plt.plot(losses)
    st.pyplot(plt)
