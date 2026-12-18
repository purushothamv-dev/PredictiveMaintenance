import argparse
from pathlib import Path
import joblib,pandas as pd
from src.data import FEATURES,validate_frame
ROOT=Path(__file__).resolve().parents[1]
def predict(input_path,output_path):
    model_path=ROOT/'reports/predictive_maintenance_model.joblib'
    if not model_path.exists(): raise FileNotFoundError('Run python -m src.train first')
    frame=pd.read_csv(input_path); validate_frame(frame); model=joblib.load(model_path); p=model.predict_proba(frame[FEATURES])[:,1]
    result=frame.copy(); result['failure_probability']=p.round(4); result['risk_level']=pd.cut(p,[-.001,.2,.5,1.001],labels=['LOW','MEDIUM','HIGH']).astype(str)
    Path(output_path).parent.mkdir(parents=True,exist_ok=True); result.to_csv(output_path,index=False); return result
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--input',required=True); parser.add_argument('--output',required=True); args=parser.parse_args(); result=predict(args.input,args.output); print(f'Scored {len(result)} rows -> {args.output}'); print(result[['failure_probability','risk_level']].head().to_string(index=False))
