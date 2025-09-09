# Stock-Market-Forecasting-Using-ML-and-DL

# 📈 Stock Market Prediction Web App

An **AI-powered stock market prediction dashboard** built with **Streamlit** and **Keras**.  
This project is more than just a model — it is a **full-stack workflow** that takes raw market data, trains a predictive model, and serves it through a **web application** where anyone can interact with predictions in real time.

---

## Why This Project?
Traditional stock prediction code often ends as a Jupyter notebook.  
Here, the workflow goes a step further:
-  **Model Training** – A Keras model is trained in a Jupyter notebook using 100-day rolling windows of stock prices.  
-  **Model Export** – The trained model is saved as a portable `.keras` file.  
-  **Web App Deployment** – A Streamlit app (`app.py`) loads the saved model, downloads fresh data, and delivers predictions **instantly** through an interactive web interface.  

This makes the project a **real-world demo** of how machine learning can be delivered as a product, not just an experiment.

---

##  Features
-  **Download real market data** (OHLCV) via [yFinance](https://pypi.org/project/yfinance/)  
-  **Analyze stock trends** with **MA50, MA100, MA200** moving averages  
-  **Deep Learning model** trained on rolling 100-day windows of closing prices  
-  **Predict vs. Actual** chart to visualize model performance  
-  **Interactive Streamlit dashboard** with sidebar controls  
-  Ready for deployment on **Streamlit Cloud**  


