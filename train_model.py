
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the Titanic dataset

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

df = pd.read_csv(url)

print("Dataset loaded successfully!")
print(df.head())

# 2. Select input features

FEATURES = ["pclass", "sex", "age", "fare"]

X = df[FEATURES]

# 3. Select target variable

y = df["survived"]

# 4. Separate numerical and categorical columns

numerical_features = ["pclass", "age", "fare"]
categorical_features = ["sex"]

# 5. Handle missing numerical values

numerical_transformer = SimpleImputer(strategy="median")

# 6. Handle categorical values

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Combine preprocessing steps

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# 8. Create machine learning pipeline

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# 9. Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 10. Train the model

model.fit(X_train, y_train)

# 11. Test the model

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 12. Save the trained model

joblib.dump(model, "model.joblib")

print("\nModel saved successfully as model.joblib!")
