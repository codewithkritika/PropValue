import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PropValue", page_icon="🏠")


@st.cache_resource
def load_model():
    with open("model/house_price_model.pkl", "rb") as f:
        return pickle.load(f)


def to_sqft(value):
    try:
        parts = [float(p) for p in str(value).split("-")]
        return sum(parts) / len(parts)
    except ValueError:
        return np.nan


@st.cache_data
def load_data():
    # Same cleaning as train_model.py
    data = pd.read_csv("Pune_House_Cleaned.csv").drop_duplicates()
    data["total_sqft"] = data["total_sqft"].apply(to_sqft)
    data["bhk"] = data["size"].str.extract(r"(\d+)", expand=False).astype(float)
    data = data.dropna(subset=["price"])
    data = data[data["total_sqft"] / data["bhk"] >= 300]
    pps = data["price"] * 100000 / data["total_sqft"]
    return data[pps.between(pps.quantile(0.02), pps.quantile(0.98))]


model = load_model()
data = load_data()

page = st.sidebar.radio(
    "Menu", ["Home", "Price Prediction", "Market Analysis", "About Project"]
)

if page == "Home":
    st.title("🏠 PropValue")
    st.subheader("House price prediction for Pune")
    st.write(
        "Enter the details of a property and get an estimated price "
        "from a machine learning model."
    )
    st.info("Choose 'Price Prediction' from the sidebar to begin.")

elif page == "Price Prediction":
    st.title("Price Prediction")
    location = st.selectbox("Location", sorted(data["site_location"].dropna().unique()))
    area_type = st.selectbox("Property type", sorted(data["area_type"].dropna().unique()))
    bhk = st.number_input("BHK", 1, 10, 2)
    typical = data.loc[data["bhk"] == bhk, "total_sqft"].median()
    if pd.isna(typical):
        typical = 500 * bhk
    typical = int(min(max(round(typical / 50) * 50, 300), 10000))
    sqft = st.number_input("Area (sq. ft.)", 300, 10000, typical, step=50, key=f"sqft_{bhk}")
    bath = st.number_input("Bathrooms", 1, 10, int(bhk), key=f"bath_{bhk}")
    balcony = st.number_input("Balconies", 0, 5, 1)

    if st.button("Predict Price"):
        row = pd.DataFrame([{
            "total_sqft": sqft, "bath": bath, "balcony": balcony, "bhk": bhk,
            "area_type": area_type, "site_location": location,
        }])
        price = model.predict(row)[0]

        if sqft / bhk < 300 or price <= 0:
            st.warning("These details are unusual, so a reliable estimate isn't possible.")
        else:
            st.success(f"Estimated price: ₹{price:.2f} lakh")
            st.metric("Price per sq. ft.", f"₹{price * 100000 / sqft:,.0f}")
            st.write(f"{bhk} BHK, {sqft} sq. ft., {bath} bathrooms, "
                     f"{balcony} balconies in {location} ({area_type})")

            similar = data[
                (data["site_location"] == location)
                & (data["bhk"] == bhk)
                & data["total_sqft"].between(sqft * 0.8, sqft * 1.2)
            ]
            st.subheader("Similar properties in the dataset")
            if similar.empty:
                st.write("No similar properties found.")
            else:
                st.dataframe(
                    similar[["site_location", "total_sqft", "bhk", "bath", "price"]].head(10),
                    hide_index=True,
                )

elif page == "Market Analysis":
    st.title("Market Analysis")

    # Only localities with at least 5 listings, so averages mean something
    stats = data.groupby("site_location")["price"].agg(["mean", "count"])
    stats = stats[stats["count"] >= 5]["mean"].sort_values()

    st.subheader("Most expensive localities (average, ₹ lakh)")
    st.bar_chart(stats.tail(10))

    st.subheader("Most affordable localities (average, ₹ lakh)")
    st.bar_chart(stats.head(10))

    st.subheader("Average price by BHK (₹ lakh)")
    st.bar_chart(data[data["bhk"].isin([1, 2, 3])].groupby("bhk")["price"].mean())

    st.subheader("Area vs price")
    st.scatter_chart(data, x="total_sqft", y="price")

else:
    st.title("About Project")
    st.write("**Objective:** estimate the price of residential property in Pune.")
    st.write("**Technologies:** Python, Pandas, NumPy, Scikit-learn, Streamlit.")
    st.write("**Algorithms compared:** Linear Regression (selected), "
             "Decision Tree, Random Forest.")
    st.write(f"**Dataset:** Pune house data, {len(data)} records after cleaning.")
    st.write("**Team members:** Kritika Khandelwal, Lavanya Patil, Madhavi Nikam, Shardul Mahamuni")