import json
from pathlib import Path
import joblib, pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,fbeta_score,roc_auc_score,average_precision_score,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data import FEATURES,TARGET,generate_dataset,validate_frame
ROOT=Path(__file__).resolve().parents[1]; REPORTS=ROOT/'reports'
def build_pipeline(estimator):
    prep=ColumnTransformer([('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),FEATURES)])
    return Pipeline([('preprocessor',prep),('classifier',estimator)])
def evaluate(y,prob):
    prob=np.asarray(prob); pred=(prob>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'f2':float(fbeta_score(y,pred,beta=2,zero_division=0)),'roc_auc':float(roc_auc_score(y,prob)),'average_precision':float(average_precision_score(y,prob)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
def main():
    data_path=ROOT/'data/machine_sensor_data.csv'
    if not data_path.exists(): data_path.parent.mkdir(exist_ok=True); generate_dataset().to_csv(data_path,index=False)
    df=pd.read_csv(data_path); validate_frame(df,True); X=df[FEATURES]; y=df[TARGET]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={'logistic_regression':build_pipeline(LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42)),'random_forest':build_pipeline(RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=-1))}
    results=[]; fitted={}
    for name,model in models.items():
        model.fit(Xtr,ytr); fitted[name]=model; results.append({'model':name,**evaluate(yte,model.predict_proba(Xte)[:,1])})
    comp=pd.DataFrame(results).sort_values('average_precision',ascending=False); name=comp.iloc[0]['model']; model=fitted[name]; probs=model.predict_proba(Xte)[:,1]; metrics=evaluate(yte,probs)
    REPORTS.mkdir(exist_ok=True); comp.to_csv(REPORTS/'model_comparison.csv',index=False)
    (REPORTS/'best_model_metrics.json').write_text(json.dumps({'selected_model':name,'metrics':metrics},indent=2))
    out=Xte.copy(); out['actual']=yte.to_numpy(); out['failure_probability']=probs; out.to_csv(REPORTS/'test_predictions.csv',index=False)
    clf=model.named_steps['classifier']; vals=clf.feature_importances_ if hasattr(clf,'feature_importances_') else abs(clf.coef_[0]); pd.DataFrame({'feature':FEATURES,'importance':vals}).sort_values('importance',ascending=False).to_csv(REPORTS/'feature_importance.csv',index=False)
    joblib.dump(model,REPORTS/'predictive_maintenance_model.joblib'); print(f'Selected model: {name}'); print(f'Average precision: {metrics["average_precision"]:.4f} | Recall: {metrics["recall"]:.4f} | F2: {metrics["f2"]:.4f}')
if __name__=='__main__': main()
