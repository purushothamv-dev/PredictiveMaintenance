import numpy as np
import pandas as pd
FEATURES = ['temperature_c','vibration_mm_s','pressure_bar','motor_current_a','operating_hours','load_pct','maintenance_days_ago','machine_age_years']
TARGET = 'failure_within_24h'
def generate_dataset(n_rows=4000, seed=42):
    if n_rows < 100: raise ValueError('n_rows must be at least 100')
    r=np.random.default_rng(seed); t=r.normal(72,11,n_rows).clip(35,120); v=r.gamma(2,1.15,n_rows).clip(.1,12); p=r.normal(6.2,.9,n_rows).clip(2.5,10); c=r.normal(18,3.8,n_rows).clip(5,35); h=r.uniform(100,30000,n_rows); l=r.beta(3,2,n_rows)*100; m=r.exponential(35,n_rows).clip(0,240); a=r.uniform(.2,20,n_rows)
    z=-5+.045*(t-70)+.38*(v-2)+.12*(c-18)+.012*(l-65)+.018*(m-30)+.07*(a-8)+.20*np.maximum(5.2-p,0); prob=1/(1+np.exp(-z)); y=r.binomial(1,prob)
    return pd.DataFrame(dict(temperature_c=t,vibration_mm_s=v,pressure_bar=p,motor_current_a=c,operating_hours=h,load_pct=l,maintenance_days_ago=m,machine_age_years=a,failure_within_24h=y)).round(3)
def validate_frame(df, require_target=False):
    required=FEATURES+([TARGET] if require_target else []); missing=sorted(set(required)-set(df.columns))
    if missing: raise ValueError('Missing required columns: '+', '.join(missing))
    if df[required].isnull().any().any(): raise ValueError('Input contains missing values')
    if require_target and not set(df[TARGET].unique()).issubset({0,1}): raise ValueError('Target must contain only 0 and 1')
