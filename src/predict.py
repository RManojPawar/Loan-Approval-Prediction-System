import numpy as np
import pandas as pd

def predict_loan(model, scaler, data):
    
    columns = [
        'Gender','Married','Dependents','Education','Self_Employed',
        'ApplicantIncome','CoapplicantIncome','LoanAmount',
        'Loan_Amount_Term','Credit_History','Property_Area'
    ]
    
    data_df = pd.DataFrame([data], columns=columns)
    data_scaled = scaler.transform(data_df)

    prediction = model.predict(data_scaled)

    return "Loan Approved" if prediction[0] == 1 else "Loan Rejected"