import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

def main():
    rng=np.random.default_rng(42)
    r=pd.Series(rng.normal(0,.01,600))
    df=pd.DataFrame({"return":r,"momentum":r.rolling(5).mean(),"volatility":r.rolling(10).std(),"sentiment":rng.normal(size=600),"target":r.shift(-1)}).dropna()
    x=df.drop(columns="target")
    y=df.target
    cut=int(len(df)*.8)
    model=make_pipeline(StandardScaler(),SelectKBest(f_regression,k=3),Ridge())
    model.fit(x.iloc[:cut-1],y.iloc[:cut-1])
    print("Model MAE",mean_absolute_error(y.iloc[cut:],model.predict(x.iloc[cut:])))
    print("Baseline MAE",mean_absolute_error(y.iloc[cut:],np.zeros(len(y)-cut)))

if __name__=="__main__":
    main()
