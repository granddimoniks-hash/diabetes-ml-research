"""Reproducible teaching experiment. Synthetic data are not clinical evidence.
Use --pima PATH to evaluate the public PIMA CSV separately (not redistributed).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE, trustworthiness
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix, roc_curve)
from catboost import CatBoostClassifier

ROOT=Path(__file__).resolve().parents[1]
SEED=42
COLS=['Age','BMI','Glucose','HbA1c','Cholesterol','SystBP']
PIMA=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
COLORS=['#187D89','#D37449','#7962AB']

def synthetic():
    rng=np.random.default_rng(SEED)
    means=[[45,26,95,5.2,190,120],[52,31,145,7.5,220,135]]
    std=[[12,4,15,.3,40,15],[10,5,35,1,50,20]]
    corr=np.eye(6); corr[1,5]=corr[5,1]=.35; corr[2,3]=corr[3,2]=.45
    frames=[]
    for i,(m,s) in enumerate(zip(means,std)):
        cov=np.diag(s)@corr@np.diag(s)
        X=rng.multivariate_normal(m,cov,500)
        X=np.maximum(X,[18,12,30,3,50,60]); X=np.round(X,2)
        df=pd.DataFrame(X,columns=COLS); df['Outcome']=i; frames.append(df)
    return pd.concat(frames,ignore_index=True).sample(frac=1,random_state=SEED).reset_index(drop=True)

def models():
    # Scaling fitted on training data before distance-based KNN imputation.
    cb=CatBoostClassifier(iterations=1000,depth=6,learning_rate=.1,loss_function='Logloss',verbose=False,random_seed=SEED,thread_count=2,allow_writing_files=False)
    rf=RandomForestClassifier(n_estimators=500,max_depth=15,min_samples_leaf=5,min_samples_split=10,random_state=SEED,n_jobs=2)
    return {'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest':rf,'CatBoost':cb}

def fit_predict(Xtrain,ytrain,Xtest):
    prep=make_pipeline(StandardScaler(),KNNImputer(n_neighbors=5))
    A=prep.fit_transform(Xtrain); B=prep.transform(Xtest)
    probs={}
    for name,m in models().items():
        m.fit(A,ytrain); probs[name]=m.predict_proba(B)[:,1]
    probs['Ensemble']=(probs['CatBoost']+probs['Random Forest'])/2
    return probs

def evaluate(df,out):
    X=df.drop(columns='Outcome'); y=df.Outcome.astype(int)
    xt,xv,yt,yv=train_test_split(X,y,test_size=.3,random_state=SEED,stratify=y)
    rows=[]; cvrows=[]; fig,ax=plt.subplots(figsize=(7,4.1)); cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    foldrows=[]
    for fold,(a,b) in enumerate(cv.split(xt,yt),1):
        for name,p in fit_predict(xt.iloc[a],yt.iloc[a],xt.iloc[b]).items():
            foldrows.append(dict(model=name,fold=fold,f1=f1_score(yt.iloc[b],p>=.5),auc=roc_auc_score(yt.iloc[b],p)))
    folds=pd.DataFrame(foldrows); folds.to_csv(out/'cv_folds.csv',index=False)
    for name,p in fit_predict(xt,yt,xv).items():
        scores=folds[folds.model==name]
        cvrows.append(dict(model=name,cv_f1_mean=scores.f1.mean(),cv_f1_sd=scores.f1.std(ddof=0),cv_auc_mean=scores.auc.mean()))
        pred=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(yv,pred,labels=[0,1]).ravel()
        rows.append(dict(model=name,f1=f1_score(yv,pred),auc=roc_auc_score(yv,p),precision=precision_score(yv,pred),recall=recall_score(yv,pred),specificity=tn/(tn+fp),tn=tn,fp=fp,fn=fn,tp=tp))
        fpr,tpr,_=roc_curve(yv,p); ax.plot(fpr,tpr,label=f'{name} ({rows[-1]["auc"]:.3f})',lw=2)
    ax.plot([0,1],[0,1],':',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.03)); ax.legend(loc='lower right',fontsize=8); fig.tight_layout(); fig.savefig(out/'roc.png',dpi=180); plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv',index=False); pd.DataFrame(cvrows).to_csv(out/'cv_metrics.csv',index=False)
    return pd.DataFrame(rows)

def tsne_example(out):
    rng=np.random.default_rng(SEED); labels=np.repeat(np.arange(3),30)
    # first two features are noisy, remaining two distinguish the three model groups
    means=np.array([[0,0,-4,-4],[0,0,4,-4],[0,0,0,4]])
    X=means[labels]+rng.normal(0,.65,(90,4)); Z=StandardScaler().fit_transform(X)
    Y=TSNE(n_components=2,perplexity=12,init='pca',learning_rate='auto',max_iter=1000,random_state=SEED).fit_transform(Z)
    fig,axes=plt.subplots(1,2,figsize=(10,4.15))
    for k,c in enumerate(COLORS):
        mask=labels==k
        for ax,vals in [(axes[0],Z[:,:2]),(axes[1],Y)]:
            ax.scatter(vals[mask,0],vals[mask,1],c=c,s=28,alpha=.86,label=f'Group {k+1}',edgecolors='white',linewidths=.35)
    axes[0].set(xlabel='Feature 1 (scaled)',ylabel='Feature 2 (scaled)',title='Only 2 of 4 original features'); axes[1].set(xlabel='t-SNE 1',ylabel='t-SNE 2',title='t-SNE uses all 4 features'); axes[1].legend(loc='best',fontsize=9); fig.tight_layout(); fig.savefig(out/'tsne_toy.png',dpi=180); plt.close(fig)
    df=pd.DataFrame(X,columns=['x1','x2','x3','x4']); df['group']=labels+1; df['tsne1']=Y[:,0]; df['tsne2']=Y[:,1]; df.to_csv(out/'toy_embedding.csv',index=False)
    (out/'toy_trustworthiness.txt').write_text(f'{trustworthiness(Z,Y,n_neighbors=5):.4f}\n')

def tsne_data(df,out):
    X=df.drop(columns='Outcome'); y=df.Outcome.to_numpy(); Z=make_pipeline(StandardScaler(),KNNImputer(n_neighbors=5)).fit_transform(X)
    Y=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',max_iter=1000,random_state=SEED).fit_transform(Z)
    fig,ax=plt.subplots(figsize=(7,4.8))
    for k,c in enumerate(COLORS[:2]):
        ax.scatter(Y[y==k,0],Y[y==k,1],s=14,c=c,alpha=.65,label=f'Outcome = {k}')
    ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2'); ax.legend(); fig.tight_layout(); fig.savefig(out/'tsne_data.png',dpi=180); plt.close(fig)
    (out/'data_trustworthiness.txt').write_text(f'{trustworthiness(Z,Y,n_neighbors=5):.4f}\n')

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--pima',type=Path); args=parser.parse_args()
    if args.pima:
        df=pd.read_csv(args.pima)
        if list(df.columns)!=PIMA: raise ValueError(f'Expected columns in order: {PIMA}')
        df[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']]=df[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']].replace(0,np.nan)
        out=ROOT/'results'/'pima'; out.mkdir(parents=True,exist_ok=True)
    else:
        df=synthetic(); (ROOT/'data').mkdir(exist_ok=True); df.to_csv(ROOT/'data'/'synthetic.csv',index=False); out=ROOT/'results'; out.mkdir(exist_ok=True)
    tsne_example(out); tsne_data(df,out); print(evaluate(df,out).to_string(index=False))

if __name__=='__main__': main()
