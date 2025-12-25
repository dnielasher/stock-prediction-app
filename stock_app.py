import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objs as go
from datetime import date, timedelta

# 1. Judul dan Deskripsi Halaman
st.set_page_config(page_title="Stock Prediction App", layout="wide")
st.title("📈 Stock Price Prediction App")
st.write("Aplikasi sederhana untuk memprediksi tren harga saham menggunakan Machine Learning (Linear Regression).")

# 2. Sidebar untuk Input User
st.sidebar.header("Pilih Saham")
# Default: BBRI (Bank BRI), tambahkan .JK untuk saham Indonesia
ticker_symbol = st.sidebar.text_input("Masukkan Kode Saham (Yahoo Finance)", "BBRI.JK")
start_date = st.sidebar.date_input("Tanggal Mulai", date(2020, 1, 1))
end_date = date.today()
n_days = st.sidebar.slider("Prediksi hari ke depan:", 1, 30, 7)

# 3. Fungsi Load Data
def load_data(ticker):
    data = yf.download(ticker, start=start_date, end=end_date)
    data.reset_index(inplace=True)
    return data

data_load_state = st.text('Loading data...')
data = load_data(ticker_symbol)
data_load_state.text('Loading data... Done!')

# 4. Tampilkan Data Mentah
st.subheader(f'Data Historis: {ticker_symbol}')
st.write(data.tail()) # Tampilkan 5 baris terakhir

# 5. Visualisasi Data Historis (Plotly)
def plot_raw_data():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="Close Price", line_color='deepskyblue'))
    fig.layout.update(title_text=f'Grafik Harga {ticker_symbol}', xaxis_rangeslider_visible=True)
    st.plotly_chart(fig)

plot_raw_data()

# 6. TRAINING MODEL (Sederhana: Linear Regression)
# Kita ubah tanggal menjadi ordinal (angka) agar bisa diproses regresi
df_train = data[['Date', 'Close']].copy()
df_train['Date_Ordinal'] = df_train['Date'].map(lambda x: x.toordinal())

X = df_train[['Date_Ordinal']]
y = df_train['Close']

model = LinearRegression()
model.fit(X, y)

# 7. MEMBUAT PREDIKSI
future_days = n_days
future_dates = [end_date + timedelta(days=x) for x in range(1, future_days+1)]
future_dates_ordinal = [[d.toordinal()] for d in future_dates]

prediction = model.predict(future_dates_ordinal)

# 8. Visualisasi Prediksi
st.subheader(f'Prediksi Tren {n_days} Hari ke Depan')

# Gabungkan data asli dan prediksi untuk plotting
fig_pred = go.Figure()

# Plot Data Asli
fig_pred.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="Data Historis", line_color='gray', opacity=0.5))

# Plot Garis Tren (Regresi) pada data latih
y_trend = model.predict(X)
fig_pred.add_trace(go.Scatter(x=data['Date'], y=y_trend, name="Garis Tren (Model)", line_color='orange', line=dict(dash='dash')))

# Plot Prediksi Masa Depan
fig_pred.add_trace(go.Scatter(x=future_dates, y=prediction, name="Prediksi Masa Depan", line_color='green', mode='lines+markers'))

fig_pred.layout.update(title_text=f'Prediksi Harga Saham vs Tren', xaxis_rangeslider_visible=False)
st.plotly_chart(fig_pred)

# Tampilkan angka prediksi dalam tabel
st.write("Tabel Harga Prediksi:")
pred_df = pd.DataFrame({'Tanggal': future_dates, 'Prediksi Harga (IDR)': prediction.flatten()})
st.dataframe(pred_df)

st.caption("Disclaimer: Model ini menggunakan Regresi Linear.")