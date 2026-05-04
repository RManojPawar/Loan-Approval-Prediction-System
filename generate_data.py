import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

data = pd.DataFrame({
    "Loan_ID": [f"LP{1000+i}" for i in range(n)],
    "Gender": np.random.choice(["Male", "Female"], n),
    "Married": np.random.choice(["Yes", "No"], n),
    "Dependents": np.random.choice(["0","1","2","3+"], n),
    "Education": np.random.choice(["Graduate", "Not Graduate"], n),
    "Self_Employed": np.random.choice(["Yes", "No"], n),
    "ApplicantIncome": np.random.randint(1500, 25000, n),
    "CoapplicantIncome": np.random.randint(0, 10000, n),
    "LoanAmount": np.random.randint(50, 700, n),
    "Loan_Amount_Term": np.random.choice([360, 180, 120, 240], n),
    "Credit_History": np.random.choice([0,1], n, p=[0.2,0.8]),
    "Property_Area": np.random.choice(["Urban","Rural","Semiurban"], n)
})

data["Loan_Status"] = (
    (data["Credit_History"] == 1) &
    (data["ApplicantIncome"] > 5000) &
    (data["LoanAmount"] < 300)
).astype(int)

# Save dataset
data.to_csv("data/loan_approval.csv", index=False)

print("Dataset generated successfully!")