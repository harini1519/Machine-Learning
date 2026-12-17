import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# dataset loading
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv", encoding='latin1')
print('Shape:', df.shape)
print(df.head())
print(df.info())

# removing customerID
df = df.drop('customerID', axis=1)

# convert TotalCharges into number
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

df = df.drop_duplicates()
df = df.dropna(subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn'])

features = [
    'tenure', 'MonthlyCharges', 'TotalCharges',
    'Contract', 'InternetService', 'PaymentMethod',
    'OnlineSecurity', 'TechSupport', 'PaperlessBilling'
]
X = df[features].copy()
y = df['Churn'].map({'Yes': 1, 'No': 0})

# 1. One-Hot Encode categoricals
X_enc = pd.get_dummies(X, drop_first=True)

# 2. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_enc, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scale numeric columns (after split)
scaler = StandardScaler()
cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

print('Intercept:', model.intercept_[0])
print('Coefficients:', model.coef_[0])

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

result = pd.DataFrame({
    'Actual Churn': y_test.values,
    'Predicted Churn': y_pred,
    'Churn Probability': np.round(y_prob, 3)
})
print(result.head(10))

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f'Accuracy: {acc:.2%}')
print('Confusion Matrix:\n', cm)
print(classification_report(y_test, y_pred))

# New customer 
new_cust = pd.DataFrame([{
    'tenure': 3, 'MonthlyCharges': 85.0,
    'TotalCharges': 255.0, 'Contract': 'Month-to-month',
    'InternetService': 'Fiber optic',
    'PaymentMethod': 'Electronic check',
    'OnlineSecurity': 'No',
    'TechSupport': 'No',
    'PaperlessBilling': 'Yes'
}])
new_enc = pd.get_dummies(new_cust).reindex(
    columns=X_enc.columns, fill_value=0)

new_enc[cols] = scaler.transform(new_enc[cols])
print("Prediction for new customer (1=Churn, 0=No Churn):", model.predict(new_enc))
print("Churn Probability:", model.predict_proba(new_enc)[0][1])