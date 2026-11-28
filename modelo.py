from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.pipeline import Pipeline
import joblib
BASE=Path(__file__).resolve().parent
OUT=BASE/'resultados'; OUT.mkdir(exist_ok=True)

def evaluar(m,X,y):
    p=m.predict(X); prob=m.predict_proba(X)[:,1]; tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(Exactitud=accuracy_score(y,p),Precisión=precision_score(y,p,zero_division=0),Sensibilidad=recall_score(y,p,zero_division=0),Especificidad=tn/(tn+fp),F1=f1_score(y,p,zero_division=0),ROC_AUC=roc_auc_score(y,prob),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def guardar(fig,n):
    fig.tight_layout(); fig.savefig(OUT/(n+'.png'),dpi=180); plt.close(fig)

def graficos(m,X,y):
    fig,ax=plt.subplots(1,2,figsize=(9,4)); ConfusionMatrixDisplay.from_estimator(m,X,y,display_labels=['0','1'],cmap='Blues',colorbar=False,ax=ax[0]); ax[0].set_title('Matriz de confusión · prueba'); RocCurveDisplay.from_estimator(m,X,y,ax=ax[1]); ax[1].plot([0,1],[0,1],'--',color='gray'); ax[1].set_title('Curva ROC · prueba'); guardar(fig,'evaluacion')
    pd.DataFrame({'real':y,'predicho':m.predict(X),'score_clase_1':m.predict_proba(X)[:,1]}).to_csv(OUT/'predicciones.csv',index=False)

def conteo(y): return {str(k):int(v) for k,v in y.value_counts().sort_index().items()}
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

def ejecutar():
    # CRISP-DM: comprensión, preparación y partición antes de balancear.
    df=pd.read_csv(BASE/'churn.csv'); X=df.drop(columns=['ID_Cliente','Abandono']); y=df.Abandono
    assert not df.isna().any().any() and df.ID_Cliente.is_unique
    tr,te,yr,yt=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    # Escalador ajustado sólo con train; SMOTE sólo durante fit.
    m=ImbPipeline([('escala',StandardScaler()),('balance',SMOTE(random_state=42)),('modelo',LogisticRegression(random_state=42,max_iter=1000))]); m.fit(tr,yr)
    esc=m.named_steps['escala']; _,yb=m.named_steps['balance'].fit_resample(esc.transform(tr),yr)
    base=Pipeline([('escala',StandardScaler()),('modelo',LogisticRegression(max_iter=1000,random_state=42))]).fit(tr,yr)
    coef=m.named_steps['modelo'].coef_[0]; fig,ax=plt.subplots(figsize=(7,3.4)); ax.barh(X.columns,coef); ax.axvline(0,color='black'); ax.set_xlabel('Coeficiente por una desviación estándar'); guardar(fig,'coeficientes')
    fig,ax=plt.subplots(figsize=(6,3.4)); ax.bar(['Original 0','Original 1','Train 0','Train 1','SMOTE 0','SMOTE 1','Test 0','Test 1'],[conteo(y)['0'],conteo(y)['1'],conteo(yr)['0'],conteo(yr)['1'],conteo(yb)['0'],conteo(yb)['1'],conteo(yt)['0'],conteo(yt)['1']]); ax.tick_params(axis='x',rotation=35); ax.set_ylabel('Registros'); guardar(fig,'balanceo')
    graficos(m,te,yt); joblib.dump(m,OUT/'modelo.joblib')
    nuevo=pd.DataFrame([[12,90.,3,5]],columns=X.columns); score=float(m.predict_proba(nuevo)[0,1]); r=dict(n=len(df),nulos=int(df.isna().sum().sum()),duplicados=int(df.duplicated().sum()),original=conteo(y),train_count=conteo(yr),test_count=conteo(yt),balance=conteo(yb),train=evaluar(m,tr,yr),test=evaluar(m,te,yt),base=evaluar(base,te,yt),coef=dict(zip(X.columns,coef)),intercepto=float(m.named_steps['modelo'].intercept_[0]),medias=dict(zip(X.columns,esc.mean_)),escalas=dict(zip(X.columns,esc.scale_)),rangos=tr.agg(['min','max']).to_dict(),nuevo=nuevo.iloc[0].to_dict(),score=score,clase=int(score>=.5))
    (OUT/'metricas.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__': ejecutar()
