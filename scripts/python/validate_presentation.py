from pathlib import Path
import math
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

E = Path('outputs/gpu/expanded')
M = Path('outputs/metrics')
D = Path('presentation/figure_data')
I = Path('data/interim')
rows = []

def check(name, actual, expected, status='VERIFIED', tol=1e-8):
    ok = math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
    rows.append(dict(check=name, status=status if ok else 'FAILED', actual=actual, expected=expected))

def limited(name, reason):
    rows.append(dict(check=name, status='LIMITED', actual=reason, expected=''))

def read(path):
    return pd.read_csv(path)

def rec(name, actual, expected, tol=1e-8):
    check(name, actual, expected, 'RECALCULATED', tol=tol)

base = pd.read_csv(I/'modeling_dataset.csv', usecols=['date','ticker','target'])
rec('Original rows', len(base), 1100462)
rec('Original tickers', base.ticker.nunique(), 571)
rec('Positive labels', base.target.sum(), 268831)
rec('Negative labels', (base.target == 0).sum(), 831631)
rec('Positive rate', base.target.mean(), 268831/1100462)
rec('Duplicate keys', base.duplicated(['date','ticker']).sum(), 0)
for file, n in [('modeling_dataset_expanded.csv',858070),('train.csv',739980),('train_expanded.csv',739960),('validation.csv',117641),('validation_expanded.csv',117641)]:
    x = pd.read_csv(I/file, usecols=['target'])
    rec(file+' rows',len(x),n)
    rec(file+' nonbinary labels',(~x.target.isin([0,1])).sum(),0)
a = read(D/'data_attrition.csv')
for j in range(1,len(a)):
    check('Attrition '+str(a.stage.iloc[j]),a.observations.iloc[j-1]-a.observations.iloc[j],a.removed.iloc[j])
check('Quality exclusion total',read(D/'quality_exclusions.csv').observations.sum(),4545)
check('Final attrition rows',a.observations.iloc[-1],len(base))
check('Retention',len(base)/a.observations.iloc[0],1100462/1405684)
limited('Raw cleaning and missing value counts','Original raw inputs and intermediate missing-value masks not independently reconstructed by this audit')
c = read(E/'historical_coverage.csv')
years = base.groupby(base.date.str[:4].astype(int)).size()
for r in c.itertuples():
    rec(f'{r.year} baseline count',years.loc[r.year],r.baseline)
    check(f'{r.year} baseline coverage',100*r.baseline/r.expected,r.baseline_pct)
    check(f'{r.year} recovered coverage',100*r.recovered/r.expected,r.recovered_pct)
limited('Expected and recovered coverage counts','Saved coverage counts used; membership calendar and recovery not rebuilt')
for file in ['test_comparison.csv','validation_comparison.csv']:
    for r in read(M/file).itertuples():
        p = f'{file} {r.model} {r.configuration}'
        tp,tn,fp,fn = r.tp,r.tn,r.fp,r.fn
        div = lambda a,b: a/b if b else 0
        for k,v in dict(accuracy=div(tp+tn,tp+tn+fp+fn),precision=div(tp,tp+fp),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),balanced_accuracy=(div(tp,tp+fn)+div(tn,tn+fp))/2,f1=div(2*tp,2*tp+fp+fn)).items():
            check(p+' '+k,v,getattr(r,k))
t = read(M/'test_comparison.csv')
b = t[t.model=='All Negative'].iloc[0]
f = t[(t.model=='Random Forest')&(t.configuration=='Optimized')].iloc[0]
check('Test sample size',b.tp+b.tn+b.fp+b.fn,241896)
check('Random benchmark AP',b.fn/241896,b.average_precision)
check('Forest relative AP improvement percent',round(100*(f.average_precision/b.average_precision-1),1),25.4)
limited('Phase 1 probability metrics','Test and validation probability files not listed; AP, ROC AUC and Brier not independently recomputed')

def metrics(name,y,p,r):
    # Reproduce the original calibration log loss clipping convention.
    # Other probability metrics use the original, unclipped probabilities.
    p_loss = np.asarray(p, dtype=np.float64)

    if name.startswith('Calibration '):
        p_loss = np.clip(p_loss, 1e-7, 1-1e-7)

    values = dict(
        average_precision=average_precision_score(y,p),
        roc_auc=roc_auc_score(y,p),
        brier_score=brier_score_loss(y,p),
        log_loss=log_loss(y,p_loss)
    )

    for k,v in values.items():
        if k in r.index:
            # Allow minor floating point differences in log loss only.
            tol = 1e-7 if k == 'log_loss' else 1e-8
            rec(name+' '+k,v,r[k],tol=tol)

x=read(E/'expanded_validation_predictions.csv')
metrics('Expanded XGBoost',x.target,x.probability,read(E/'expanded_validation.csv').iloc[0])
x=read(E/'ensemble_validation_predictions.csv')
for _,r in read(E/'ensemble_comparison.csv').iterrows():
    if r.model in x.columns:
        metrics('Ensemble '+r.model,x.target,x[r.model],r)
    else:
        limited('Ensemble '+r.model,'No matching probability column')
a=read(E/'expanded_ablation.csv')
full=a.loc[a.features.eq(30),'average_precision']
if len(full)==1:
    for r in a.itertuples():
        check('Ablation '+r.experiment+' relative change',100*(r.average_precision/full.iloc[0]-1),r.relative_ap_change_pct)
else:
    limited('Ablation reference','Expected one 30-feature reference row')
limited('Ablation individual model AP','Not all ablation predictions saved')
g=read(E/'expanded_importance.csv')
for r in g.itertuples():
    check('Normalized gain '+r.feature,r.gain/g.gain.sum(),r.normalized_gain)
check('Normalized gain sum',g.normalized_gain.sum(),1)
for path,n in [(E/'optuna_trials.csv',500),(E.parent/'optuna_trials.csv',300)]:
    t=read(path).query("state == 'COMPLETE'")
    check(str(path)+' completed trials',len(t),n)
    for r in t.itertuples():
        check(str(path)+' objective '+str(r.number),np.mean([r.user_attrs_ap_2020,r.user_attrs_ap_2021,r.user_attrs_ap_2022]),r.value)
    if n==500:
        check('Expanded best trial',t.loc[t.value.idxmax(),'number']+1,465)
        check('Expanded best AP rounded',round(t.value.max(),6),.369528)
x=read(E/'calibration_evaluation_predictions.csv')
c=read(E/'calibration_comparison.csv').set_index('method')
rel=read(E/'calibration_reliability.csv')
rec('Calibration evaluation count',len(x),59279)
for method,r in c.iterrows():
    metrics('Calibration '+method,x.target,x[method],r)
    rec(method+' mean probability',x[method].mean(),r.mean_probability)
    rec(method+' observed rate',x.target.mean(),r.actual_positive_rate)
    bins=rel[rel.method==method]
    check(method+' ECE from saved bins',(bins.absolute_error*bins.weight).sum(),r.ece)
    check(method+' bin count',bins.observations.sum(),len(x))
check('ECE reduction rounded percent',round(100*(1-c.loc['Platt scaling','ece']/c.loc['Uncalibrated','ece']),1),60.8)
limited('ECE bin reconstruction','Bin edge convention not verified; ECE checked from saved reliability bins')
x=read(E/'confidence_predictions.csv')
rec('Confidence baseline rate',x.target.mean(),c.loc['Platt scaling','actual_positive_rate'])
for r in read(E/'confidence_daily_selection.csv').itertuples():
    # Test ceiling selection, consistent with approximate daily fractions.
    selected=pd.concat([g.nlargest(math.ceil(len(g)*r.daily_top_fraction),'event_probability') for _,g in x.groupby('date')])
    p=f'Daily top {r.daily_top_fraction:.0%}'
    rec(p+' count',len(selected),r.observations)
    rec(p+' coverage',len(selected)/len(x),r.coverage)
    rec(p+' precision',selected.target.mean(),r.precision)
    rec(p+' mean probability',selected.event_probability.mean(),r.mean_probability)
    rec(p+' lift',selected.target.mean()/x.target.mean(),r.lift)
report=pd.DataFrame(rows)
report.to_csv(D/'numerical_audit.csv',index=False)
print(report.status.value_counts().to_string())
print(report[report.status.isin(['FAILED','LIMITED'])].to_string(index=False))
print('Saved',D/'numerical_audit.csv')
raise SystemExit(int(report.status.eq('FAILED').any()))
