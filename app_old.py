
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="PropValue | House Price Predictor",
    page_icon="🏡",
    layout="wide"
)

# Website title
st.title("🏡 PropValue")
st.subheader("Smart House Price Prediction System")

st.write(
    "Predict approximate property prices using "
    "Machine Learning."
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "Price Prediction", "Market Analysis", "About"]
)

if page == "Home":

    st.header("Welcome to PropValue")

    st.write(
        "Find the estimated value of a property "
        "based on its location and features."
    )

    st.info("Our system uses Machine Learning to estimate property prices.")

elif page == "Price Prediction":

    st.header("🏠 Predict Your Property Price")

    location = st.selectbox(
        "Select Location",
        ["Wakad", "Baner", "Hinjawadi", "Kothrud", "Hadapsar"]
    )

    area = st.number_input(
        "Property Area (sq. ft.)",
        min_value=100,
        max_value=10000,
        value=1000
    )

    bhk = st.selectbox(
        "Number of Bedrooms",
        [1, 2, 3, 4]
    )

    bathrooms = st.selectbox(
        "Number of Bathrooms",
        [1, 2, 3, 4]
    )

    if st.button("Predict Price"):
        st.success("Property details submitted successfully!")
        st.write("Location:", location)
        st.write("Area:", area, "sq. ft.")
        st.write("BHK:", bhk)
        st.write("Bathrooms:", bathrooms)
        st.warning("ML model will be connected in the next stage.")

elif page == "Market Analysis":

    st.header("Property Market Analysis")
    st.write("Location-wise property price analysis will appear here.")

elif page == "About":

    st.header("About PropValue")

    st.write(
        "PropValue is a Python and Machine Learning "
        "based house price prediction project."
    )

    st.write("Technologies: Python, Pandas, Scikit-learn and Streamlit.")
