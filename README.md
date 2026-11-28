# Regresión logística: abandono de clientes

Práctica de laboratorio · Módulo III · CRISP-DM.

## Publicación en GitHub y Streamlit Community Cloud

1. Descomprime el ZIP. En https://github.com/new crea un repositorio (nombre sugerido: `regresion-logistica-lab`). Elige privado si no tienes permiso para hacer públicos los datos; comprueba los permisos del docente.
2. En el repositorio selecciona **Add file > Upload files**. Arrastra los archivos y la carpeta `resultados` del ZIP descomprimido, no el ZIP. Confirma con **Commit changes**. Verifica que `app.py`, `modelo.py` y `requirements.txt` estén en la raíz y que `resultados/` tenga los archivos de modelo.
3. En https://share.streamlit.io/ inicia sesión, conecta GitHub y selecciona **Create app**. Indica el repositorio, la rama `main` y `app.py` como archivo principal. En Advanced settings selecciona Python 3.13 (versión usada al entrenar). Selecciona Deploy.
4. Abre la URL real que genere Streamlit y prueba este caso: 12 meses, 90 USD, 3 reclamaciones, 5 días de uso → puntuación 98.14 %, clase 1 con umbral 0.5.
5. Copia el enlace del repositorio y de la aplicación al informe. Toma capturas de la interfaz y la simulación. Comparte la app solo con los usuarios autorizados, especialmente si el repositorio es privado.

No se necesita Supabase. Los modelos se cargan desde los archivos .joblib ya entrenados y no se reentrenan durante cada visita. No se almacena historial de predicciones.

## Ejecución local (opcional)

Con Python 3.13 y una terminal abierta en esta carpeta:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Para regenerar los modelos, gráficos y métricas antes de actualizar el repositorio: `python modelo.py`. Los archivos .joblib deben proceder de este proyecto; no cargar archivos de origen desconocido.

## Contenido

- `modelo.py`: entrenamiento y evaluación reproducible.
- `app.py`: simulador interactivo y métricas.
- `requirements.txt`: dependencias de Python.
- `resultados/`: modelo(s), métricas, gráficos y predicciones.
- `ejecucion.txt`: salida del entrenamiento.

## Datos y permiso de uso

churn.csv: archivo suministrado para la práctica. No se ha verificado autorización de redistribución ni si contiene datos reales. Usar repositorio privado y compartir solo con personas autorizadas, salvo confirmación expresa de que puede publicarse.

## Estado

Se verificó la carga del modelo y la predicción de ejemplo con las versiones usadas al entrenar. Se verificó sintaxis de app.py; no se ha publicado ni ejecutado visualmente en Streamlit Community Cloud. Si la instalación falla, revisa los logs, verifica Python 3.13 y las versiones de requirements.txt.
