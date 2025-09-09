import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler

# Load Model
model = load_model("Stock Predictions Model.keras")

# App Title
st.set_page_config(page_title="📈 Stock Market Predictor", layout="wide")
st.title("📊 Stock Market Predictor")

# Sidebar
st.sidebar.header("Settings")
stock = st.sidebar.text_input("Enter Stock Symbol", "GOOG")
start = st.sidebar.date_input("Start Date", pd.to_datetime("2012-01-01"))
end = st.sidebar.date_input("End Date", pd.to_datetime("2022-12-31"))

# Download Data
data = yf.download(stock, start, end)

st.subheader(f"Stock Data for {stock}")
st.dataframe(data.tail(10))  # show last 10 rows

# Split Data
data_train = pd.DataFrame(data.Close[0:int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

# Scaling
scaler = MinMaxScaler(feature_range=(0,1))
past_100_days = data_train.tail(100)
data_test = pd.concat([past_100_days, data_test], ignore_index=True)
data_test_scale = scaler.fit_transform(data_test)

#  Moving Averages Visualization (Plotly)
st.subheader("📉 Price vs Moving Averages")
fig = go.Figure()
fig.add_trace(go.Scatter(y=data.Close, name="Closing Price", line=dict(color="green")))
fig.add_trace(go.Scatter(y=data.Close.rolling(50).mean(), name="MA50", line=dict(color="red")))
fig.add_trace(go.Scatter(y=data.Close.rolling(100).mean(), name="MA100", line=dict(color="blue")))
fig.add_trace(go.Scatter(y=data.Close.rolling(200).mean(), name="MA200", line=dict(color="orange")))
fig.update_layout(title=f"{stock} Closing Price & Moving Averages",
                  xaxis_title="Days",
                  yaxis_title="Price",
                  template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

# Prepare Data for Prediction
x = []
y = []
for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i])
    y.append(data_test_scale[i,0])
x, y = np.array(x), np.array(y)

# Prediction
predict = model.predict(x)
scale = 1/scaler.scale_
predict = predict * scale
y = y * scale

#  Prediction vs Original (Plotly)
st.subheader(" Predicted Price vs Actual Price")
fig2 = go.Figure()
fig2.add_trace(go.Scatter(y=y, name="Actual Price", line=dict(color="green")))
fig2.add_trace(go.Scatter(y=predict.flatten(), name="Predicted Price", line=dict(color="red")))
fig2.update_layout(title=f"{stock} Prediction vs Actual",
                   xaxis_title="Time",
                   yaxis_title="Price",
                   template="plotly_dark")
st.plotly_chart(fig2, use_container_width=True)
