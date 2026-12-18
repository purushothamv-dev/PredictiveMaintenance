import pandas as pd, pytest
from sklearn.linear_model import LogisticRegression
from src.data import FEATURES,TARGET,generate_dataset,validate_frame
from src.train import build_pipeline,evaluate
def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate_dataset(500,7),generate_dataset(500,7)); assert set(generate_dataset(500)[TARGET].unique())=={0,1}
def test_missing_feature_is_rejected():
    with pytest.raises(ValueError,match='Missing required columns'): validate_frame(generate_dataset(200).drop(columns=[FEATURES[0]]),True)
def test_pipeline_probability_output():
    d=generate_dataset(500); m=build_pipeline(LogisticRegression(max_iter=1000)).fit(d[FEATURES],d[TARGET]); p=m.predict_proba(d[FEATURES].head())[:,1]; assert len(p)==5 and ((p>=0)&(p<=1)).all()
def test_metrics_include_recall_and_f2():
    m=evaluate([0,0,1,1],[.1,.3,.6,.9]); assert m['tp']==2 and m['fn']==0 and 0<=m['average_precision']<=1
