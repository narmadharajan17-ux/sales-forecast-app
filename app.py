import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Page Setup
# -----------------------------
st.set_page_config(page_title="Sales Forecasting App", layout="wide")

# -----------------------------
# Custom UI Design
# -----------------------------
st.markdown("""
<style>
.main {background-color: #f4f6f9;}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.title("📊 Sales Forecasting Dashboard")
st.write("Upload your dataset and predict future sales")

# -----------------------------
# Upload CSV
# -----------------------------
file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file, encoding='latin1')

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📁 Dataset Preview")
    st.dataframe(df.head())
    st.markdown('</div>', unsafe_allow_html=True)

    # -----------------------------
    # Detect Column Names
    # -----------------------------
    date_col = None
    sales_col = None
    discount_col = None

    for col in df.columns:
        if "date" in col.lower():
            date_col = col
        if "sales" in col.lower():
            sales_col = col
        if "discount" in col.lower():
            discount_col = col

    if date_col and sales_col:

        df[date_col] = pd.to_datetime(df[date_col])

        df['Day'] = df[date_col].dt.day
        df['Month'] = df[date_col].dt.month
        df['Year'] = df[date_col].dt.year
        df['DayOfWeek'] = df[date_col].dt.dayofweek

        if discount_col:
            df['Discount'] = df[discount_col]
        else:
            df['Discount'] = 0

        # -----------------------------
        # Visualization
        # -----------------------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📈 Sales Trend")

        fig, ax = plt.subplots()
        ax.plot(df[date_col], df[sales_col])
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

        # -----------------------------
        # Heatmap
        # -----------------------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🔥 Correlation Heatmap")

        corr = df[['Sales','Discount','Day','Month','Year','DayOfWeek']].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm')
        st.pyplot(plt)
        st.markdown('</div>', unsafe_allow_html=True)

        # -----------------------------
        # Model
        # -----------------------------
        X = df[['Day', 'Month', 'Year', 'DayOfWeek', 'Discount']]
        y = df[sales_col]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = LinearRegression()
        model.fit(X_train, y_train)

        # -----------------------------
        # Sidebar Input
        # -----------------------------
        st.sidebar.header("🔮 Predict Sales")

        day = st.sidebar.slider("Day", 1, 31, 1)
        month = st.sidebar.slider("Month", 1, 12, 1)
        year = st.sidebar.number_input("Year", 2023, 2035, 2026)
        dayofweek = st.sidebar.slider("DayOfWeek", 0, 6, 0)
        discount = st.sidebar.slider("Discount", 0, 50, 10)

        input_data = np.array([[day, month, year, dayofweek, discount]])
        prediction = model.predict(input_data)

        # -----------------------------
        # Prediction Output
        # -----------------------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("💰 Predicted Sales")
        st.success(f"₹ {prediction[0]:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

        # -----------------------------
        # Model Evaluation
        # -----------------------------
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📊 Model Performance")
        st.write(f"MAE: {mae:.2f}")
        st.write(f"RMSE: {rmse:.2f}")
        st.write(f"R² Score: {r2:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

        # -----------------------------
        # Actual vs Predicted
        # -----------------------------
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📉 Actual vs Predicted")

        fig2, ax2 = plt.subplots()
        ax2.scatter(y_test, y_pred)
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        st.pyplot(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

        # -----------------------------
        # Download Predictions
        # -----------------------------
        result_df = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": y_pred
        })

        csv = result_df.to_csv(index=False).encode('utf-8')

        st.download_button(
            "⬇️ Download Predictions",
            csv,
            "predictions.csv",
            "text/csv"
        )

    else:
        st.error("❌ Dataset must contain Date and Sales columns")

else:
    st.info("👆 Upload your dataset to start")
