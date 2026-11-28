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

st.subheader('Cómo interpretar los errores y aciertos')
test=r['test']; tn,fp,fn,tp=(test[k] for k in ('TN','FP','FN','TP')); total=tn+fp+fn+tp
st.dataframe(pd.DataFrame([{'Real / Predicho':'Clase 0', 'Predicho 0':tn,'Predicho 1':fp},{'Real / Predicho':'Clase 1','Predicho 0':fn,'Predicho 1':tp}]),hide_index=True)
st.write(f'En {total} registros de prueba hubo {tp} verdaderos positivos (alertas correctas), {tn} verdaderos negativos (casos normales correctamente identificados), {fp} falsos positivos (alertas innecesarias) y {fn} falsos negativos (casos positivos que no se detectaron).')
st.dataframe(pd.DataFrame([
    ['Exactitud',f'({tp} + {tn}) / {total}',test['Exactitud'],'Proporción de aciertos entre todos los registros.'],
    ['Precisión',f'{tp} / ({tp} + {fp})',test['Precisión'],'De las alertas emitidas, cuántas fueron correctas.'],
    ['Sensibilidad',f'{tp} / ({tp} + {fn})',test['Sensibilidad'],'De todos los positivos reales, cuántos fueron detectados.'],
    ['Especificidad',f'{tn} / ({tn} + {fp})',test['Especificidad'],'De los negativos reales, cuántos se reconocieron correctamente.'],
    ['F1',f'2 × {tp} / (2 × {tp} + {fp} + {fn})',test['F1'],'Resume el equilibrio entre precisión y sensibilidad.'],
    ['ROC-AUC','Área bajo la curva ROC',test['ROC_AUC'],'Capacidad para ordenar positivos por encima de negativos; 0.5 equivale al azar.']
],columns=['Métrica','Cálculo en prueba','Resultado','Interpretación']).style.format({'Resultado':'{:.2%}'}),hide_index=True)
st.write(f'En la prueba se detectaron {tp} de {tp+fn} clientes que realmente abandonaron. Los {fn} casos omitidos podrían representar oportunidades de retención perdidas; las {fp} falsas alarmas implican contactos o incentivos innecesarios.')
st.subheader('Comparación antes y después de SMOTE')
st.dataframe(pd.DataFrame({'Sin SMOTE':{k:r['base'][k] for k in metricas},'Con SMOTE':{k:r['test'][k] for k in metricas}}).style.format('{:.2%}'))
st.write('SMOTE aumenta los ejemplos de abandono durante el entrenamiento. La prueba no se modifica. La sensibilidad mejora, pero aumenta el número de falsas alarmas; por eso se debe evaluar el costo de retener clientes.')
st.subheader('Simulador')
val={}
for k,v in r['rangos'].items():
    labels={'Antiguedad_Meses':'Antigüedad (meses)','Pago_Mensual_USD':'Pago mensual (USD)','Reclamaciones_3M':'Reclamaciones en 3 meses','Uso_App_Dias_Mes':'Días de uso de la app al mes'}
    tipo=float if k=='Pago_Mensual_USD' else int
    val[k]=st.number_input(labels[k],min_value=tipo(v['min']),max_value=tipo(v['max']),value=tipo(r['nuevo'][k]))
for k in ['Antiguedad_Meses','Reclamaciones_3M','Uso_App_Dias_Mes']: val[k]=int(val[k])
m=cargar_modelo(OUT/'modelo.joblib'); X=pd.DataFrame([val]); score=float(m.predict_proba(X)[0,1]); umbral=st.slider('Umbral de alerta',0.0,1.0,.5,.05)
st.metric('Puntuación clase positiva',f'{score:.2%}'); st.write('Alerta (1)' if score>=umbral else 'Sin alerta (0)'); st.caption('Puntuación orientativa, no probabilidad real calibrada. Las métricas históricas corresponden al umbral 0.5; cambiar el umbral solo modifica la alerta de este ejemplo.')

st.subheader('Cálculo de la predicción')
z={k:(val[k]-r['medias'][k])/r['escalas'][k] for k in val}
lineal=r['intercepto']+sum(r['coef'][k]*z[k] for k in z)
st.dataframe(pd.DataFrame([{'Variable':k,'Entrada':val[k],'Media de ajuste':r['medias'][k],'Desviación estándar':r['escalas'][k],'Valor estandarizado':z[k],'Coeficiente':r['coef'][k],'Aporte':z[k]*r['coef'][k]} for k in z]).round(4),hide_index=True)
st.write(f"Intercepto = {r['intercepto']:.4f}. Suma lineal = {lineal:.4f}. Función sigmoide: 1 / (1 + exp(−suma lineal)) = {score:.4f}.")
st.write(f"Como {score:.4f} {'≥' if score>=umbral else '<'} {umbral:.2f}, se emite {'una alerta de abandono' if score>=umbral else 'una clasificación sin alerta'}. La alerta apoya la priorización; no certifica el comportamiento futuro.")

# Explicación del entorno de despliegue (no modifica el modelo entrenado).
with st.expander('¿Cómo funciona la aplicación publicada?'):
    st.write('GitHub conserva el código, datos, métricas y modelos entrenados. Streamlit Community Cloud ejecuta app.py e instala las dependencias de requirements.txt. Python carga los modelos desde resultados/ y transforma las entradas en una predicción. No se requiere Supabase porque no se guardan nuevas observaciones ni historiales. Las predicciones no reentrenan el modelo.')
