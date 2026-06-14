import streamlit as st
import numpy as np
import pickle
import pandas as pd
from tensorflow.keras.models import load_model
import plotly.graph_objects as go

st.set_page_config(page_title="Apple Stock Prediction", page_icon="📈", layout="wide")

@st.cache_resource
def load_lstm_model():
    return load_model("lstm_model.h5", compile=False)

model = load_lstm_model()

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

last_60 = np.load("last_60.npy")
df = pd.read_csv("AAPL.csv")

df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

st.title("📈 Apple Stock Price Prediction using LSTM")

days = st.sidebar.slider("Select Prediction Days",1,100,30)

st.subheader("📉 Historical Stock Price")

fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index,y=df['Close'],mode='lines',name='Closing Price'))
st.plotly_chart(fig, use_container_width=True)

if st.button("Predict Future Prices 🚀"):

    future_predictions = []
    current_input = last_60.copy()

    for i in range(days):
        pred = model.predict(current_input.reshape(1,60,1), verbose=0)
        future_predictions.append(pred[0][0])
        current_input = np.vstack((current_input[1:], pred))

    future_predictions = scaler.inverse_transform(
        np.array(future_predictions).reshape(-1,1)
    )

    last_date = df.index[-1]

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days
    )

    df_pred = pd.DataFrame({
        "Date": future_dates,
        "Predicted Price": future_predictions.flatten()
    })

    df_pred.set_index("Date", inplace=True)

    st.line_chart(df_pred)
    st.dataframe(df_pred)

st.caption("Developed by Mahesh Kale")
