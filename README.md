# Titanic Survival Prediction App 🚢

## Project Overview
An interactive Machine Learning web application built using Python and Streamlit to predict the probability of survival of Titanic passengers based on passenger class, gender, age, and ticket fare.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Features
- Interactive passenger input interface.
- Random Forest Classification model.
- Real-time survival prediction.
- Survival probability visualization.
- Saved and reusable ML model.

## Project Structure
```text
Titanic_Survival_App/
│
├── train_model.py
├── app.py
├── model.joblib
├── requirements.txt
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Project

Train and save the model:

```bash
python train_model.py
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

## Model
The application uses a Random Forest Classifier trained on historical Titanic passenger data to estimate survival probability.

## Disclaimer
This project is developed for educational purposes and demonstrates the practical implementation of Machine Learning and interactive web application development.

## Author
Data Science & AI Project – Project 05 