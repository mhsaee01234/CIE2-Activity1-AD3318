
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #183153;
}
div[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)


# Load dataset and train model
@st.cache_resource
def train_model():

    housing = fetch_california_housing(as_frame=True)

    X = housing.data
    y = housing.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    }

    return model, metrics, X


# Header
st.title("🏠 California House Price Predictor")

st.write(
    "Predict median house values in California using "
    "Multiple Linear Regression."
)

st.markdown("---")

try:
    model, metrics, X = train_model()

    # Model performance
    st.subheader("📊 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"${metrics['MAE'] * 100000:,.0f}")
    col2.metric("RMSE", f"${metrics['RMSE'] * 100000:,.0f}")
    col3.metric("R² Score", f"{metrics['R2']:.3f}")

    st.markdown("---")

    # User inputs
    st.subheader("🏡 Enter House Details")

    st.write("Provide the following details to estimate the house price.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            med_inc = st.number_input(
                "Median Income (in $10,000s)",
                min_value=0.0,
                max_value=20.0,
                value=5.0,
                step=0.1
            )

            house_age = st.number_input(
                "House Age (years)",
                min_value=1.0,
                max_value=60.0,
                value=25.0,
                step=1.0
            )

            ave_rooms = st.number_input(
                "Average Rooms",
                min_value=1.0,
                max_value=20.0,
                value=5.0,
                step=0.1
            )

            ave_bedrms = st.number_input(
                "Average Bedrooms",
                min_value=0.5,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

        with col2:
            population = st.number_input(
                "Population",
                min_value=1.0,
                max_value=50000.0,
                value=1000.0,
                step=100.0
            )

            ave_occup = st.number_input(
                "Average Occupancy",
                min_value=0.5,
                max_value=20.0,
                value=3.0,
                step=0.1
            )

            latitude = st.number_input(
                "Latitude",
                min_value=32.0,
                max_value=42.0,
                value=36.0,
                step=0.1
            )

            longitude = st.number_input(
                "Longitude",
                min_value=-125.0,
                max_value=-114.0,
                value=-120.0,
                step=0.1
            )

        submitted = st.form_submit_button(
            "🔍 Predict House Price",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude
        }])

        prediction = model.predict(input_data)[0]

        price = prediction * 100000

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        st.success("House price prediction completed!")

        st.metric(
            "Estimated Median House Value",
            f"${price:,.2f}"
        )

        st.caption(
            "Prediction is an estimate based on the California "
            "Housing Dataset. Actual market prices may differ."
        )

    st.markdown("---")

    st.subheader("ℹ️ About This Project")

    st.write("""
    This project uses Multiple Linear Regression, a supervised
    Machine Learning algorithm.

    **Dataset:** California Housing Dataset

    **Algorithm:** Multiple Linear Regression

    **Input Features:** 8 housing-related attributes

    **Target:** Median House Value

    **Evaluation Metrics:** MAE, RMSE and R² Score
    """)

    st.markdown("---")
    st.caption("Developed using Python, Scikit-learn and Streamlit.")

except Exception as e:
    st.error("Unable to load the model or dataset.")
    st.exception(e)
