from pathlib import Path
import json, hashlib, time, platform, warnings, gc
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, RocCurveDisplay
from sklearn.feature_selection import VarianceThreshold
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
import cloudpickle

from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import SelectKBest, f_classif
THREADS=6
RANK_COLUMNS=['Revenue Growth','Market Cap','Revenue','Total assets','SG&A to Revenue',
 'R&D to Revenue','Deferred revenue','Earnings Yield','Free Cash Flow Yield','ROE','ROIC',
 'Gross Margin','Profit Margin','Debt to Assets','Debt to Equity','Current ratio',
 'Net Income Growth','EPS Growth','Inventory Growth','Asset Growth','Debt Growth',
 'Operating Cash Flow growth','Free Cash Flow growth','Price to Sales Ratio','PB ratio',
 'Enterprise Value over EBITDA','Weighted Average Shares Growth','Net Cash/Marketcap']

def v2_row_features(frame,mode='raw'):
    x=frame.copy(); numeric=x.select_dtypes(include='number').columns
    added={
        'row_missing_count':x[numeric].isna().sum(axis=1).astype(float),
        'row_zero_count':x[numeric].eq(0).sum(axis=1).astype(float),
        'row_negative_count':x[numeric].lt(0).sum(axis=1).astype(float),
    }
    den=x['Total assets'].abs().where(x['Total assets'].abs()>1e-8)
    for c in ['Revenue','Net Income','Operating Cash Flow','Free Cash Flow',
              'Cash and cash equivalents','Total debt','Working Capital',
              'Retained earnings (deficit)','Market Cap']:
        added['assets_scaled__'+c]=x[c]/den
    if mode!='raw':
        amounts=['Revenue','Gross Profit','Operating Income','Net Income','EBITDA',
           'Operating Cash Flow','Free Cash Flow','Deferred revenue','Total debt',
           'Cash and cash equivalents','Retained earnings (deficit)','Working Capital',
           'Capital Expenditure','SG&A Expense','R&D Expenses','Stock-based compensation',
           'Net Debt','Total current liabilities','Total current assets',
           'Goodwill and Intangible Assets','Issuance (buybacks) of shares']
        for denominator in ['Total assets','Revenue','Market Cap']:
            d=x[denominator].abs().where(x[denominator].abs()>1e-8)
            for c in amounts:
                if c!=denominator: added[f'ratio__{c}__{denominator}']=x[c]/d
        added['cash_minus_debt_assets']=(x['Cash and cash equivalents']-x['Total debt'])/den
        added['accruals_assets']=(x['Net Income']-x['Operating Cash Flow'])/den
        added['earnings_minus_fcf_assets']=(x['Net Income']-x['Free Cash Flow'])/den
        added['equity_to_assets']=x['Total shareholders equity']/den
        added['price_estimate']=x['Market Cap']/x['Weighted Average Shs Out'].abs().where(x['Weighted Average Shs Out'].abs()>1e-8)
        for c in ['Revenue','Net Income','Operating Cash Flow','Free Cash Flow','Total assets','Total debt']:
            added['has_positive__'+c]=x[c].gt(0).astype(float).where(x[c].notna())
        added['near_empty_financials']=x[numeric].notna().sum(axis=1).lt(10).astype(float)
    x=pd.concat([x,pd.DataFrame(added,index=x.index)],axis=1)
    numbers=x.select_dtypes(include='number').columns
    x[numbers]=x[numbers].replace([np.inf,-np.inf],np.nan).clip(-1e30,1e30)
    return x

class FoldFeatures(BaseEstimator,TransformerMixin):
    def __init__(self,mode='raw',top_k=None): self.mode=mode; self.top_k=top_k
    def fit(self,x,y=None):
        z=row_features(x,self.mode)
        self.ranks_={}
        if self.mode in ['sector','value_sector']:
            for c in RANK_COLUMNS:
                self.ranks_[(c,'__GLOBAL__')]=np.sort(z[c].dropna().to_numpy())
                for sector,g in z.groupby('Sector'):
                    a=np.sort(g[c].dropna().to_numpy())
                    if len(a)>=10: self.ranks_[(c,sector)]=a
            z=self._add_ranks(z)
        # Remove columns with no usable variation, using the fitting fold only.
        numeric=z.select_dtypes(include='number').columns.tolist()
        usable=[c for c in numeric if z[c].nunique(dropna=True)>1]
        if self.top_k is not None:
            score=[]
            for c in usable:
                a=z[c].fillna(z[c].median()).to_numpy()
                score.append((abs(roc_auc_score(y,a)-0.5),c))
            usable=[c for _,c in sorted(score,reverse=True)[:self.top_k]]
        self.columns_=usable+['Sector']
        return self
    def _add_ranks(self,z):
        added={}
        for c in RANK_COLUMNS:
            result=np.full(len(z),np.nan)
            for sector in z.Sector.unique():
                ix=np.flatnonzero(z.Sector.to_numpy()==sector)
                a=self.ranks_.get((c,sector),self.ranks_[(c,'__GLOBAL__')])
                if len(a):
                    values=z[c].iloc[ix].to_numpy()
                    ranks=(np.searchsorted(a,values,side='left')+np.searchsorted(a,values,side='right'))/(2*len(a))
                    ranks[np.isnan(values)]=np.nan
                    result[ix]=ranks
            added['sector_rank__'+c]=result
        return pd.concat([z,pd.DataFrame(added,index=z.index)],axis=1)
    def transform(self,x):
        z=row_features(x,self.mode)
        if self.mode in ['sector','value_sector']: z=self._add_ranks(z)
        return z[self.columns_].copy()

def signed_log(a): return np.sign(a)*np.log1p(np.abs(a))
def clip_scaled(a): return np.clip(a,-10,10)
def onehot_preprocess(columns,impute=False,svm=False):
    steps=[]
    if svm: steps.append(('log',FunctionTransformer(signed_log)))
    if impute or svm: steps.append(('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)))
    if svm: steps.extend([('scale',RobustScaler()),('clip',FunctionTransformer(clip_scaled))])
    numeric=Pipeline(steps) if steps else 'passthrough'
    return ColumnTransformer([('num',numeric,[c for c in columns if c!='Sector']),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Sector'])])

def fit_bundle(spec,x,labels,seed):
    features=FoldFeatures(spec.get('features','raw'),spec.get('top_k'))
    z=features.fit_transform(x,labels)
    kind=spec['kind']; p=spec.get('params',{}).copy()
    lr=p.pop('learning_rate',None)
    if kind=='cat':
        model=CatBoostClassifier(**p,learning_rate=0.04 if lr is None else lr,loss_function='Logloss',verbose=False,
            thread_count=THREADS,random_seed=seed,cat_features=['Sector'],allow_writing_files=False)
    elif kind=='lgb':
        model=LGBMClassifier(**p,learning_rate=0.035 if lr is None else lr,verbosity=-1,n_jobs=THREADS,random_state=seed)
    elif kind=='xgb':
        model=XGBClassifier(**p,learning_rate=0.04 if lr is None else lr,tree_method='hist',eval_metric='auc',
            n_jobs=THREADS,random_state=seed)
    elif kind=='svm': model=SVC(**p,probability=True,class_weight='balanced',random_state=seed)
    elif kind=='et': model=ExtraTreesClassifier(**p,n_jobs=THREADS,random_state=seed)
    elif kind=='rf': model=RandomForestClassifier(**p,n_jobs=THREADS,random_state=seed)
    elif kind=='hgb': model=HistGradientBoostingClassifier(**p,learning_rate=0.04 if lr is None else lr,early_stopping=False,random_state=seed)
    else: raise ValueError(kind)
    if kind=='lgb' and spec.get('native_category',False):
        categories=sorted(z.Sector.unique())
        renames={c:f'f{i}' for i,c in enumerate(z.columns) if c!='Sector'}
        z=z.rename(columns=renames)
        z['Sector']=pd.Categorical(z.Sector,categories=categories)
        model.fit(z,labels,categorical_feature=['Sector'])
        return dict(features=features,model=model,categories=categories,renames=renames)
    if kind!='cat':
        prep=onehot_preprocess(z.columns,impute=spec.get('impute',False),svm=kind=='svm')
        model=Pipeline([('prepare',prep),('model',model)])
    model.fit(z,labels)
    return dict(features=features,model=model,categories=None)

def predict_bundle(bundle,x):
    z=bundle['features'].transform(x)
    if bundle['categories'] is not None:
        z=z.rename(columns=bundle['renames'])
        z['Sector']=pd.Categorical(z.Sector,categories=bundle['categories'])
    return bundle['model'].predict_proba(z)[:,1]

def row_features(frame,mode='raw'):
    base_mode='ratios' if mode in ['value','value_sector'] else mode
    x=v2_row_features(frame,base_mode)
    if mode not in ['value','value_sector']: return x
    def ratio(a,b): return a/b.abs().where(b.abs()>1e-8)
    price=ratio(x['Market Cap'],x['Weighted Average Shs Out'])
    added={
        'value_price_to_graham':ratio(price,x['Graham Number']),
        'value_graham_to_price':ratio(x['Graham Number'],price),
        'value_enterprise_to_market':ratio(x['Enterprise Value'],x['Market Cap']),
        'value_net_debt_enterprise':ratio(x['Net Debt'],x['Enterprise Value']),
        'value_current_assets_market':ratio(x['Total current assets'],x['Market Cap']),
        'value_tangible_assets_market':ratio(x['Tangible Asset Value'],x['Market Cap']),
        'value_equity_market':ratio(x['Total shareholders equity'],x['Market Cap']),
        'value_operating_cf_net_income':ratio(x['Operating Cash Flow'],x['Net Income']),
        'value_deferred_revenue_revenue':ratio(x['Deferred revenue'],x['Revenue']),
        'growth_eps_minus_income':x['EPS Growth']-x['Net Income Growth'],
        'growth_income_minus_revenue':x['Net Income Growth']-x['Revenue Growth'],
        'growth_cf_minus_income':x['Operating Cash Flow growth']-x['Net Income Growth'],
        'growth_fcf_minus_cf':x['Free Cash Flow growth']-x['Operating Cash Flow growth'],
        'growth_debt_minus_assets':x['Debt Growth']-x['Asset Growth'],
        'growth_inventory_minus_revenue':x['Inventory Growth']-x['Revenue Growth'],
        'growth_receivables_minus_revenue':x['Receivables growth']-x['Revenue Growth'],
        'growth_revenue_minus_sga':x['Revenue Growth']-x['SG&A Expenses Growth'],
        'growth_quality_yield':x['Earnings Yield']*x['EPS Growth'].clip(-5,5),
        'growth_cf_yield':x['Free Cash Flow Yield']*x['Operating Cash Flow growth'].clip(-5,5),
        'quality_profit_asset_turnover':x['Profit Margin']*x['assetTurnover'],
        'quality_cash_margin_gap':x['Free Cash Flow margin']-x['Profit Margin'],
    }
    for label,one,stem in [('revenue','Revenue Growth','Revenue'),
        ('income','Net Income Growth','Net Income'),('cf','Operating Cash Flow growth','Operating CF')]:
        for horizon in [3,5,10]:
            c=f'{horizon}Y {stem} Growth (per Share)'
            if c in x: added[f'growth_{label}_one_minus_{horizon}y']=x[one]-x[c]
        a=f'3Y {stem} Growth (per Share)'; b=f'5Y {stem} Growth (per Share)'
        if a in x and b in x: added[f'growth_{label}_3_minus_5']=x[a]-x[b]
    extra=pd.DataFrame(added,index=x.index).replace([np.inf,-np.inf],np.nan).clip(-1e30,1e30)
    return pd.concat([x,extra],axis=1)

class FinancialView(BaseEstimator,TransformerMixin):
 def __init__(self,view='all'):self.view=view
 def fit(self,x,y=None):
  z=self.make(x);self.columns_=[c for c in z if c=='Sector' or z[c].nunique(dropna=True)>1];return self
 def make(self,x):
  z=row_features(x,'value')
  if self.view=='compact':
   keys=['ratio','yield','growth','margin','turnover','roe','roa','roic','per share','debt to','cash flow to','payout','coverage','price to','assets_scaled','value_','quality_','row_','near_empty','positive','accrual','cash_minus','earnings_minus','equity_to']
   z=z[[c for c in z if c=='Sector' or any(k in c.lower() for k in keys)]]
  if self.view=='quality':
   keys=['yield','growth','margin','turnover','roe','roa','roic','price to','pb ratio','pe ratio','debt to','coverage','row_','value_','quality_']
   z=z[[c for c in z if c=='Sector' or any(k in c.lower() for k in keys)]]
  return z
 def transform(self,x):return self.make(x)[self.columns_]

def newfit(s,x,labels,seed):
 f=FinancialView(s['view']);z=f.fit_transform(x,labels)
 steps=[('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True))]
 if s.get('quantile'):steps.append(('quantile',QuantileTransformer(n_quantiles=min(200,len(x)),output_distribution='normal',random_state=seed)))
 else:steps.extend([('log',FunctionTransformer(signed_log)),('scale',StandardScaler())])
 numeric=Pipeline(steps)
 prep=ColumnTransformer([('num',numeric,[c for c in z if c!='Sector']),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Sector'])])
 p=s['params'].copy();kind=s['kind']
 if kind=='svm':model=SVC(**p,probability=True,random_state=seed)
 elif kind=='lr':model=LogisticRegression(**p,max_iter=2500,random_state=seed)
 elif kind=='mlp':model=MLPClassifier(**p,max_iter=350,early_stopping=True,n_iter_no_change=25,random_state=seed)
 elif kind=='rf':model=RandomForestClassifier(**p,n_jobs=THREADS,random_state=seed)
 elif kind=='et':model=ExtraTreesClassifier(**p,n_jobs=THREADS,random_state=seed)
 elif kind=='lgb':model=LGBMClassifier(**p,verbosity=-1,n_jobs=THREADS,random_state=seed)
 elif kind=='cat':model=CatBoostClassifier(**p,verbose=False,thread_count=THREADS,random_seed=seed,allow_writing_files=False)
 pipeline=[('prepare',prep)]
 if s.get('top'):pipeline.append(('select',SelectKBest(f_classif,k=s['top'])))
 pipeline.append(('model',model));model=Pipeline(pipeline);model.fit(z,labels)
 return {'features':f,'model':model,'categories':None}

class RedundancyView(FinancialView):
 def fit(self,x,y=None):
  z=row_features(x,'value');numeric=z.select_dtypes(include='number').columns
  self.columns_=[];seen=set()
  for c in numeric:
   if z[c].nunique(dropna=True)<2:continue
   h=hashlib.sha256(pd.util.hash_pandas_object(z[c],index=False).values.tobytes()).hexdigest()
   if h not in seen:self.columns_.append(c);seen.add(h)
  if self.view=='pruned':
   corr=z[self.columns_].corr(method='spearman').abs().fillna(0)
   order=sorted(self.columns_,key=lambda c:z[c].isna().sum())
   kept=[]
   for c in order:
    if not kept or corr.loc[c,kept].max()<.98:kept.append(c)
   self.columns_=kept
  self.columns_+=['Sector'];return self
 def transform(self,x):return row_features(x,'value')[self.columns_]
FinancialView=RedundancyView


def tab_cols(frame):
 keep=[];seen=set()
 for c in frame:
  if frame[c].nunique(dropna=True)<2:continue
  h=hashlib.sha256(pd.util.hash_pandas_object(frame[c],index=False).values.tobytes()).hexdigest()
  if h not in seen:keep.append(c);seen.add(h)
 numeric=[c for c in keep if c!='Sector']
 corr=frame[numeric].rank(pct=True).corr().abs().fillna(0)
 ordered=sorted(numeric,key=lambda c:frame[c].isna().sum());chosen=[]
 for c in ordered:
  if not chosen or corr.loc[c,chosen].max()<.95:chosen.append(c)
 return chosen+['Sector']
