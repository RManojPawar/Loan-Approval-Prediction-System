from src.preprocessing import load_and_preprocess
from src.model import train_model
from src.evaluation import evaluate
from src.predict import predict_loan

import matplotlib.pyplot as plt
import seaborn as sns

df = load_and_preprocess('data/loan_approval.csv')

plt.figure()
sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status (0=Rejected, 1=Approved)")
plt.ylabel("Count")
plt.show()

plt.figure()
sns.boxplot(x='Loan_Status', y='ApplicantIncome', data=df)
plt.title("Applicant Income vs Loan Status")
plt.show()

plt.figure()
sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
plt.title("Credit History Impact on Loan Approval")
plt.show()

plt.figure()
sns.countplot(x='Property_Area', hue='Loan_Status', data=df)
plt.title("Property Area vs Loan Approval")
plt.show()

plt.figure(figsize=(10,6))
numeric_df = df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()
model, scaler, X_test, y_test = train_model(df)

evaluate(model, X_test, y_test)
sample = [1, 1, 1, 1, 0, 8000, 2000, 200, 360, 1, 2]

result = predict_loan(model, scaler, sample)
print("\nPrediction:", result)