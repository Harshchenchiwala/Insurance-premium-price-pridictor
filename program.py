import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle


data = pd.read_excel("premiums.xlsx", engine="openpyxl")

#Select the train value
X = data[["Age", "BMI_Category", "Gender", "Smoking_Status", "Region"]]
y = data["Annual_Premium_Amount"]

# One-hot encode 
X = pd.get_dummies(X, drop_first=True)

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved as model.pkl")
