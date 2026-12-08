# AgroInferencia U4 - listo para publicar

## GitHub y Streamlit Community Cloud

1. Crea un repositorio GitHub para este proyecto.
2. Sube a la RAIZ: `dashboard_cloud.py`, `proyecto_integrador_u4.py` y `requirements.txt`.
3. En https://share.streamlit.io/ selecciona el repositorio y como archivo principal `dashboard_cloud.py`.
4. Pulsa Deploy; espera a que termine la instalacion de dependencias.
5. Abre la direccion real `https://...streamlit.app` asignada y verifica los filtros.
6. Copia esa URL al informe Overleaf y entregala en Classroom.

En la primera ejecucion cloud, `dashboard_cloud.py` crea automaticamente el CSV local con 100 parcelas (semilla DuckDB 0.42). No es necesario subir `outputs/` ni la base DuckDB a GitHub. Al reiniciarse un contenedor se pueden regenerar los mismos datos, sujetos a la version de DuckDB. Los resultados originales se registraron en Windows con DuckDB 2.0.1.

**Importante:** `localhost:8501` no es una URL publica.
