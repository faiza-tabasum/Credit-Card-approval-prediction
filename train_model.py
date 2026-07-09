import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load final dataset
data = pd.read_csv("dataset/final_dataset.csv")

print("Dataset Shape:", data.shape)
print(data.head())

# Encode categorical columns
encoder = LabelEncoder()

object_columns = data.select_dtypes(include=['object']).columns

for column in object_columns:
    data[column] = encoder.fit_transform(data[column].astype(str))

print("\nObject columns encoded:")
print(object_columns)

data.fillna(0, inplace=True)

print("\nEncoded Dataset:")
print(data.head())

from sklearn.model_selection import train_test_split

# Features and Target
X = data.drop("TARGET", axis=1)
y = data["TARGET"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create Logistic Regression Model
lr_model = LogisticRegression(max_iter=1000)

# Train the model
lr_model.fit(X_train, y_train)

# Predict
y_pred = lr_model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nLogistic Regression Accuracy:", accuracy)

from sklearn.tree import DecisionTreeClassifier

# Decision Tree Model
dt_model = DecisionTreeClassifier(random_state=42)

# Train
dt_model.fit(X_train, y_train)

# Predict
dt_pred = dt_model.predict(X_test)

# Accuracy
dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDecision Tree Accuracy:", dt_accuracy)

from sklearn.ensemble import RandomForestClassifier

# Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
rf_model.fit(X_train, y_train)

# Predict
rf_pred = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:", rf_accuracy)

import joblib

# Save the trained Random Forest model
joblib.dump(rf_model, "models/credit_card_model.pkl")

print("\nModel saved successfully!")