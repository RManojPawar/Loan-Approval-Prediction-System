import pandas as pd

def load_and_preprocess(path):
    df = pd.read_csv(path)

    df.ffill(inplace=True)

    df['Gender'] = df['Gender'].map({'Male':0, 'Female':1})
    df['Married'] = df['Married'].map({'Yes':1, 'No':0})
    df['Education'] = df['Education'].map({'Graduate':1, 'Not Graduate':0})
    df['Self_Employed'] = df['Self_Employed'].map({'Yes':1, 'No':0})
    df['Property_Area'] = df['Property_Area'].map({'Urban':2,'Semiurban':1,'Rural':0})

    df['Dependents'] = df['Dependents'].replace('3+', 3).astype(int)

    return df