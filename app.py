from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
st.set_page_config(page_title='Regresión logística: abandono de clientes',layout='wide')
BASE=Path(__file__).resolve().parent
OUT=BASE/'resultados'
if not (OUT/'metricas.json').exists():
    st.error('Faltan los resultados del entrenamiento. Sube la carpeta resultados/ completa o ejecuta python modelo.py.'); st.stop()
r=json.loads((OUT/'metricas.json').read_text(encoding='utf-8'))
@st.cache_resource
def cargar_modelo(ruta):
    return joblib.load(ruta)  # cargar solo modelos propios de este repositorio
st.title("Regresión logística: abandono de clientes")
st.caption('Módulo III · Metodología CRISP-DM · Prototipo académico')
st.markdown('Revisa el modelo entrenado y utiliza el simulador con datos de ejemplo. Clase 1 significa alerta; clase 0 significa sin alerta.')
st.subheader('Balance y resultados')
st.dataframe(pd.DataFrame([{'Conjunto':et,'Clase 0 (activo)':r[k]['0'],'Clase 1 (abandono)':r[k]['1']} for k,et in [('original','Original'),('train_count','Entrenamiento'),('balance','Entrenamiento tras SMOTE'),('test_count','Prueba')]]),hide_index=True)
st.caption('SMOTE crea observaciones sintéticas solo para el entrenamiento. La prueba conserva su proporción original.')
metricas=['Exactitud','Precisión','Sensibilidad','Especificidad','F1','ROC_AUC']
st.dataframe(pd.DataFrame({f:{k:r[f][k] for k in metricas} for f in ['train','test']}).style.format('{:.2%}'))
st.caption('Exactitud: aciertos totales. Precisión: alertas correctas. Sensibilidad: positivos detectados. Especificidad: negativos detectados. F1: equilibrio entre precisión y sensibilidad. ROC-AUC: capacidad de ordenar positivos por encima de negativos.')
st.image(str(OUT/'evaluacion.png'))
st.image(str(OUT/'balanceo.png')); st.image(str(OUT/'coeficientes.png'))
st.subheader('Simulador')
val={}
for k,v in r['rangos'].items():
    labels={'Antiguedad_Meses':'Antigüedad (meses)','Pago_Mensual_USD':'Pago mensual (USD)','Reclamaciones_3M':'Reclamaciones en 3 meses','Uso_App_Dias_Mes':'Días de uso de la app al mes'}
    tipo=float if k=='Pago_Mensual_USD' else int
    val[k]=st.number_input(labels[k],min_value=tipo(v['min']),max_value=tipo(v['max']),value=tipo(r['nuevo'][k]))
for k in ['Antiguedad_Meses','Reclamaciones_3M','Uso_App_Dias_Mes']: val[k]=int(val[k])
m=cargar_modelo(OUT/'modelo.joblib'); X=pd.DataFrame([val]); score=float(m.predict_proba(X)[0,1]); umbral=st.slider('Umbral de alerta',0.0,1.0,.5,.05)
st.metric('Puntuación clase positiva',f'{score:.2%}'); st.write('Alerta (1)' if score>=umbral else 'Sin alerta (0)'); st.caption('Puntuación orientativa, no probabilidad real calibrada. Las métricas históricas corresponden al umbral 0.5; cambiar el umbral solo modifica la alerta de este ejemplo.')
