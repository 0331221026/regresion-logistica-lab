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
st.markdown('Esta aplicación ayuda a anticipar el riesgo de abandono y priorizar acciones. Los resultados se expresan directamente en el contexto de clientes.')
st.subheader('Balance y resultados')
st.dataframe(pd.DataFrame([{'Conjunto':et,'Continuó activo':r[k]['0'],'Abandonó el servicio':r[k]['1']} for k,et in [('original','Original'),('train_count','Entrenamiento'),('balance','Entrenamiento tras SMOTE'),('test_count','Prueba')]]),hide_index=True)
st.caption('SMOTE crea observaciones sintéticas solo para el entrenamiento. La prueba conserva su proporción original.')
metricas=['Exactitud','Precisión','Sensibilidad','Especificidad','F1','ROC_AUC']
st.dataframe(pd.DataFrame({f:{k:r[f][k] for k in metricas} for f in ['train','test']}).rename(columns={'train':'Entrenamiento','test':'Prueba'}).style.format('{:.2%}'))
st.caption('Exactitud: proporción de clientes clasificados correctamente. Sensibilidad: proporción de abandonos reales detectados. Precisión: proporción de alertas que correspondieron a un abandono real.')
st.image(str(OUT/'evaluacion.png'))
st.image(str(OUT/'balanceo.png')); st.image(str(OUT/'coeficientes.png'))

st.subheader('Cómo interpretar los errores y aciertos')
test=r['test']; tn,fp,fn,tp=(test[k] for k in ('TN','FP','FN','TP')); total=tn+fp+fn+tp
st.dataframe(pd.DataFrame([{'Situación real':'Cliente que continuó activo', 'Sin alerta':tn,'Alerta de abandono':fp},{'Situación real':'Cliente que abandonó','Sin alerta':fn,'Alerta de abandono':tp}]),hide_index=True)
st.write(f'**VP (verdaderos positivos):** {tp} clientes con abandono real que recibieron una alerta. **VN (verdaderos negativos):** {tn} clientes activos correctamente identificados.')
st.write(f'**FP (falsos positivos):** {fp} alertas de abandono que no correspondieron a un evento real. **FN (falsos negativos):** {fn} clientes con abandono real que el sistema no detectó.')
st.subheader('Fórmulas y resultados en la prueba')
for titulo,formula,resultado,explicacion in [
 ('Exactitud',r'\frac{VP+VN}{VP+VN+FP+FN}',test['Exactitud'],f'{tp+tn} de {total} clientes fueron clasificados correctamente.'),
 ('Precisión de las alertas',r'\frac{VP}{VP+FP}',test['Precisión'],f'De {tp+fp} alertas, {tp} correspondieron a abandonos reales.'),
 ('Sensibilidad (recall)',r'\frac{VP}{VP+FN}',test['Sensibilidad'],f'De {tp+fn} abandonos reales, se detectaron {tp}; {fn} quedaron sin detectar.'),
 ('Especificidad',r'\frac{VN}{VN+FP}',test['Especificidad'],f'De {tn+fp} clientes activos, se reconocieron correctamente {tn}.'),
 ('F1',r'\frac{2VP}{2VP+FP+FN}',test['F1'],'Resume la precisión de las alertas y la detección de eventos reales. No equivale a la exactitud.'),
 ('ROC-AUC',r'AUC=\int_0^1 TPR(FPR)\,dFPR',test['ROC_AUC'],'Mide la capacidad de ordenar casos con mayor riesgo por encima de casos sin evento; 0,5 representa el azar. TPR = sensibilidad; FPR = tasa de falsas alarmas.')]:
    st.markdown(f'**{titulo}: {resultado:.2%}**'); st.latex(formula); st.write(explicacion)
st.latex(r'\text{Tasa de error}=\frac{FP+FN}{VP+VN+FP+FN}')
st.write(f'Tasa de error = ({fp} + {fn}) / {total} = {(fp+fn)/total:.2%}. Se cometieron {fp+fn} errores en {total} clientes de prueba.')
st.latex(r'FNR=\frac{FN}{VP+FN},\qquad FPR=\frac{FP}{VN+FP}')
st.write(f'Se omitió el {fn/(tp+fn):.2%} de los abandonos reales y se alertó incorrectamente al {fp/(tn+fp):.2%} de los clientes activos.')
st.subheader('¿Qué tan confiable es para tomar decisiones?')
st.write(f'El modelo acierta en {test["Exactitud"]:.2%} de la prueba, detecta {tp} de {tp+fn} abandonos reales y solo {tp} de {tp+fp} alertas corresponden a eventos reales. La exactitud por sí sola no basta: un sistema que siempre dijera que no habrá abandono acertaría en {(tn+fp)/total:.2%}, pero no detectaría ningún abandono.')
st.write(f'Comparación ajuste/prueba: sensibilidad {r["train"]["Sensibilidad"]:.2%} / {test["Sensibilidad"]:.2%}; F1 {r["train"]["F1"]:.2%} / {test["F1"]:.2%}. La diferencia indica que el rendimiento puede disminuir en observaciones nuevas; una sola partición no garantiza generalización.')
st.warning('Útil como apoyo para priorizar contactar al cliente, revisar sus reclamos y ofrecer una medida de retención; no debe usarse como diagnóstico definitivo. Las falsas alarmas generan trabajo adicional y los eventos omitidos pueden causar pérdidas. Las métricas provienen de una prueba histórica y no son una garantía futura.')
st.subheader('Comparación antes y después de SMOTE')
st.dataframe(pd.DataFrame({'Sin SMOTE':{k:r['base'][k] for k in metricas},'Con SMOTE':{k:r['test'][k] for k in metricas}}).style.format('{:.2%}'))
st.write('SMOTE aumenta los ejemplos de abandono durante el entrenamiento. La prueba no se modifica. La sensibilidad mejora, pero aumenta el número de falsas alarmas; por eso se debe evaluar el costo de retener clientes.')
st.subheader('Evaluación de un cliente: predicción de abandono')
val={}
for k,v in r['rangos'].items():
    labels={'Antiguedad_Meses':'Antigüedad (meses)','Pago_Mensual_USD':'Pago mensual (USD)','Reclamaciones_3M':'Reclamaciones en 3 meses','Uso_App_Dias_Mes':'Días de uso de la app al mes'}
    tipo=float if k=='Pago_Mensual_USD' else int
    val[k]=st.number_input(labels[k],min_value=tipo(v['min']),max_value=tipo(v['max']),value=tipo(r['nuevo'][k]))
for k in ['Antiguedad_Meses','Reclamaciones_3M','Uso_App_Dias_Mes']: val[k]=int(val[k])
m=cargar_modelo(OUT/'modelo.joblib'); X=pd.DataFrame([val]); score=float(m.predict_proba(X)[0,1]); umbral=st.slider('Umbral de alerta',0.0,1.0,.5,.05)
st.metric('Riesgo estimado de abandono por el modelo',f'{score:.2%}')
if score>=umbral:
    st.error(f'ALERTA DE ABANDONO: el cliente evaluado presenta un riesgo estimado de {score:.2%}, igual o superior al umbral de {umbral:.2%}. Se recomienda contactar al cliente, revisar sus reclamos y ofrecer una medida de retención.')
else:
    st.success(f'SIN ALERTA DE ABANDONO: el cliente evaluado presenta un riesgo estimado de {score:.2%}, inferior al umbral de {umbral:.2%}. Se recomienda mantener el seguimiento y la atención habitual del cliente.')
st.caption('El porcentaje es la salida del modelo entrenado con SMOTE, no una probabilidad real calibrada ni la exactitud del modelo. Las métricas históricas corresponden al umbral 50 %; cambiarlo solo modifica esta decisión.')

st.subheader('Cálculo de la predicción')
z={k:(val[k]-r['medias'][k])/r['escalas'][k] for k in val}
lineal=r['intercepto']+sum(r['coef'][k]*z[k] for k in z)
st.dataframe(pd.DataFrame([{'Variable':labels[k],'Entrada':val[k],'Media de ajuste':r['medias'][k],'Desviación estándar':r['escalas'][k],'Valor estandarizado':z[k],'Coeficiente':r['coef'][k],'Aporte':z[k]*r['coef'][k]} for k in z]).round(4),hide_index=True)
st.latex(r'z_i=\frac{x_i-\mu_i}{\sigma_i},\quad s=b_0+\sum_i b_i z_i,\quad p=\frac{1}{1+e^{-s}}')
st.write('La estandarización permite comparar variables con diferentes unidades; cada coeficiente se multiplica por su valor estandarizado. La función sigmoide convierte la suma en una puntuación entre 0 y 1.')
st.write(f"Intercepto = {r['intercepto']:.4f}. Suma lineal = {lineal:.4f}. Función sigmoide: 1 / (1 + exp(−suma lineal)) = {score:.4f}.")
st.write(f"Como {score:.4f} {'≥' if score>=umbral else '<'} {umbral:.2f}, se emite {'una alerta de abandono' if score>=umbral else 'una clasificación sin alerta'}. La alerta apoya la priorización; no certifica el comportamiento futuro.")

# Explicación del entorno de despliegue (no modifica el modelo entrenado).
with st.expander('¿Cómo funciona la aplicación publicada?'):
    st.write('GitHub conserva el código, datos, métricas y modelos entrenados. Streamlit Community Cloud ejecuta app.py e instala las dependencias de requirements.txt. Python carga los modelos desde resultados/ y transforma las entradas en una predicción. No se requiere Supabase porque no se guardan nuevas observaciones ni historiales. Las predicciones no reentrenan el modelo.')
