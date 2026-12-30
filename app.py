
import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# --------------------------------
# 2. CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.main {
    background-color: #f4f7fb;
}

h1 {
    color: #17365d;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}

div.stButton > button {
    background-color: #17365d;
    color: white;
    width: 100%;
    border-radius: 10px;
    height: 45px;
    font-size: 17px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# --------------------------------
# 4. APPLICATION TITLE
# --------------------------------

st.title("🚢 Titanic Survival Predictor")

st.markdown(
    '<p class="subtitle">Explore how passenger information '
    'influences survival predictions.</p>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    "Enter passenger details below to estimate "
    "the probability of survival."
)

# --------------------------------
# 5. USER INPUT SECTION
# --------------------------------

st.subheader("Passenger Information")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Ticket Class",
        [1, 2, 3]
    )

    age = st.slider(
        "Passenger Age",
        min_value=1,
        max_value=80,
        value=30
    )

with col2:
    sex = st.radio(
        "Gender",
        ["female", "male"]
    )

    fare = st.slider(
        "Ticket Fare",
        min_value=0.0,
        max_value=500.0,
        value=30.0
    )

st.divider()

# --------------------------------
# 6. PREDICTION SECTION
# --------------------------------

if st.button("Predict Survival"):

    try:

        if not os.path.exists("model.joblib"):
            st.error(
                "Model file is missing. "
                "Please train and save the model first."
            )
            st.stop()

        model = load_model()

        # Create input DataFrame

        input_data = pd.DataFrame(
            [[pclass, sex, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        # Generate prediction

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        survival_probability = probabilities[
            list(model.classes_).index(1)
        ]

        # Display result

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{survival_probability:.1%}"
        )

        st.progress(float(survival_probability))

        if prediction == 1:

            st.success(
                "The model predicts that this passenger "
                "would have survived."
            )

        else:

            st.warning(
                "The model predicts that this passenger "
                "would not have survived."
            )

        st.caption(
            "This is an educational machine learning model "
            "trained on historical Titanic passenger data. "
            "It is not a factual determination."
        )

    except FileNotFoundError:

        st.error("Model file not found.")

    except Exception as e:

        st.error("Something went wrong. Please check the inputs.")

st.divider()

st.caption("Titanic Survival Prediction | Data Science & AI Project 05")
