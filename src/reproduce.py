"""Run the selected v7 recipe. No model search or leaderboard tuning."""
import gc
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from src.final_model import fit_bundle, newfit, predict_bundle, tab_cols

CHECKPOINT_NAME='tabicl-classifier-v2-20260212.ckpt'
CHECKPOINT_SHA='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
REVISION='4dcd344ece2c00be9e831fdd35bed57b5ad83e19'

def project_root(start=None):
    start=Path(start or Path.cwd()).resolve()
    for p in [start,*start.parents]:
        if (p/'data/train_data.csv').exists() and (p/'src/model_specs.json').exists(): return p
    raise FileNotFoundError('Open the notebook from the repository root or analysis directory.')

def rank(a): return rankdata(a,method='average')/(len(a)+1)

def reconstruct(root=None):
    """Reconstruct the exact scored blend from recorded component predictions."""
    root=project_root(root)
    sample=pd.read_csv(root/'data/sampleSubmission.csv')
    reference=pd.read_csv(root/'results/reference_v4_scores.csv',float_precision='round_trip')
    tab=pd.read_csv(root/'results/tabicl_test_scores.csv',float_precision='round_trip')
    a=reference.set_index('Name').loc[sample.Name,'Class'].to_numpy()
    b=tab.set_index('Name').loc[sample.Name,'score'].to_numpy()
    sub=sample.copy();sub.Class=.4*rank(a)+.6*rank(b)
    original=pd.read_csv(root/'submissions/final_submission.csv')
    assert sub.Name.tolist()==original.Name.tolist()
    np.testing.assert_allclose(sub.Class,original.Class,atol=1e-12,rtol=0)
    out=root/'reproduced';out.mkdir(exist_ok=True)
    sub.to_csv(out/'submission.csv',index=False)
    check={'mode':'recorded_component_reconstruction','rows':len(sub),'max_absolute_score_difference':float(np.max(np.abs(sub.Class-original.Class))),'matches_original_within_1e_12':True}
    (out/'verification.json').write_text(json.dumps(check,indent=2))
    print(json.dumps(check,indent=2))
    return sub

def run(root=None):
    root=project_root(root)
    out=root/'reproduced';out.mkdir(exist_ok=True)
    expected=json.loads((root/'results/input_sha256.json').read_text())
    for name,digest in expected.items():
        assert hashlib.sha256((root/'data'/name).read_bytes()).hexdigest()==digest,name
    train=pd.read_csv(root/'data/train_data.csv')
    test=pd.read_csv(root/'data/test_data.csv')
    sample=pd.read_csv(root/'data/sampleSubmission.csv')
    y=train.Class.astype(int)
    raw=train.drop(columns=['Name','Class']).copy();xt=test[raw.columns].copy()
    nums=raw.select_dtypes(include='number').columns
    for x in [raw,xt]:
        x[nums]=x[nums].replace([np.inf,-np.inf],np.nan).clip(-1e30,1e30)
        x.Sector=x.Sector.astype('string').fillna('__MISSING__').astype(str)
    h=pd.util.hash_pandas_object(raw,index=False).astype(str)
    groups=np.where(raw[nums].notna().sum(axis=1)>=10,'features_'+h,'company_'+train.Name.astype(str))
    cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=3102031).split(raw,y,groups))
    specs=json.loads((root/'src/model_specs.json').read_text())
    means=[]
    with threadpool_limits(limits=6):
        for spec in specs['base']+[specs['rf'],specs['dedup']]:
            scores=np.zeros(len(test))
            for fold,(tr,va) in enumerate(cv):
                seed=(3102050 if spec['name']=='rf_dedup_02' else 3102130)+fold
                b=(newfit if spec['name']=='rf_dedup_02' else fit_bundle)(spec,raw.iloc[tr],y.iloc[tr],seed)
                scores+=predict_bundle(b,xt).astype(float)/5
                del b;gc.collect()
                print(spec['name'],'fold',fold+1,flush=True)
            means.append(scores)
            np.save(out/(spec['name']+'.npy'),scores)
    reference=np.mean(means[:3],axis=0)
    v3=.75*rank(reference)+.25*rank(means[3])
    v4=.7*rank(v3)+.3*rank(means[4])
    np.save(out/'v4_scores.npy',v4)
    # Only public synthetic prior weights are downloaded. No stock rows are uploaded.
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    from tabicl import TabICLClassifier
    import torch
    torch.set_num_threads(8)
    checkpoint=root/'models'/CHECKPOINT_NAME
    if not checkpoint.exists():
        from huggingface_hub import hf_hub_download
        checkpoint=Path(hf_hub_download(repo_id='jingang/TabICL',filename=CHECKPOINT_NAME,revision=REVISION,token=False))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==CHECKPOINT_SHA
    tab=np.zeros(len(test))
    for fold,(tr,va) in enumerate(cv):
        cols=tab_cols(raw.iloc[tr])
        model=TabICLClassifier(n_estimators=4,batch_size=1,n_jobs=8,device='cpu',model_path=str(checkpoint),allow_auto_download=False,random_state=3102360+fold,verbose=False)
        model.fit(raw.iloc[tr][cols],y.iloc[tr])
        tab+=model.predict_proba(xt[cols])[:,1].astype(float)/5
        del model;gc.collect()
        print('TabICL fold',fold+1,flush=True)
    score=.4*rank(v4)+.6*rank(tab)
    submission=sample.copy()
    submission.Class=pd.Series(score,index=test.Name).loc[sample.Name].to_numpy()
    original=pd.read_csv(root/'submissions/final_submission.csv')
    assert submission.Name.tolist()==original.Name.tolist()==sample.Name.tolist()
    assert len(submission)==1488 and list(submission)==['Name','Class']
    error=float(np.max(np.abs(submission.Class.to_numpy()-original.Class.to_numpy())))
    submission.to_csv(out/'submission.csv',index=False)
    result={'rows':len(submission),'max_absolute_score_difference':error,'matches_original_within_1e_6':error<=1e-6,'submission_sha256':hashlib.sha256((root/'submissions/final_submission.csv').read_bytes()).hexdigest()}
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    if error>1e-6:
        print('The refit differs from the scored artifact. See results/refit_verification.json and README limitations.',flush=True)
    return submission

if __name__=='__main__': run()
