"""Dashboard interactivo Streamlit - Proyecto Integrador U4.
Ejecutar después de generar los datos:
    python -m streamlit run dashboard_u4.py
"""
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from proyecto_integrador_u4 import analizar, graficar, crear_base_duckdb, guardar_csv

ROOT = Path(__file__).resolve().parent
RUTA = ROOT / 'outputs' / 'telemetria_100_parcelas.csv'

st.set_page_config(page_title='AgroInferencia | Proyecto U4',
                   page_icon='🌱', layout='wide')
st.title('🌱 AgroInferencia | Proyecto integrador U4')
st.caption('Invernadero inteligente · Datos académicos simulados · Semilla DuckDB 0.42')

if not RUTA.exists():
    # En Streamlit Cloud no existe el CSV local de Windows. Se crea
    # automaticamente con la misma simulacion determinista DuckDB.
    with st.spinner('Preparando los datos simulados por primera vez...'):
        try:
            datos_iniciales = crear_base_duckdb()
            guardar_csv(datos_iniciales, analizar(datos_iniciales))
        except Exception as exc:
            st.error(f'No fue posible generar la telemetria: {exc}')
            st.stop()

@st.cache_data
def leer_csv(ruta):
    return pd.read_csv(ruta)

data = leer_csv(str(RUTA))
st.sidebar.header('Filtros dinámicos')
seleccion = st.sidebar.multiselect(
    'Tratamiento', ['Tratamiento_A','Tratamiento_B'],
    default=['Tratamiento_A','Tratamiento_B'],
    format_func=lambda x:'A · Tradicional' if x.endswith('_A') else 'B · Bioestimulante')
rmin,rmax=float(data.volumen_riego.min()),float(data.volumen_riego.max())
rr=st.sidebar.slider('Volumen de riego (m³/ha)', rmin,rmax,(rmin,rmax),step=1.0)
fmin,fmax=float(data.fertilizante_kg.min()),float(data.fertilizante_kg.max())
fr=st.sidebar.slider('Fertilizante (kg/ha)', fmin,fmax,(fmin,fmax),step=1.0)

filtrado=data.loc[
    data.tipo_tratamiento.isin(seleccion) &
    data.volumen_riego.between(*rr) &
    data.fertilizante_kg.between(*fr)
].copy()

if len(filtrado) < 6:
    st.warning('Los filtros dejan menos de 6 parcelas. Amplía los rangos.')
    st.stop()
try:
    a=analizar(filtrado)
except Exception as exc:
    st.warning(f'No se puede ajustar un modelo con este filtro: {exc}')
    st.stop()
inf=a['inferencia']

col1,col2,col3,col4=st.columns(4)
col1.metric('Parcelas', f'{len(filtrado)} / {len(data)}')
col2.metric('Rendimiento promedio', f'{filtrado.rendimiento_ton.mean():.2f} ton/ha')
col3.metric('R² ajustado',f'{a["r2_ajustado"]*100:.2f}%')
col4.metric('p unilateral (B > A)',f'{inf["p"]:.3g}' if inf else 'No calculable')

st.caption('Los indicadores se recalculan al filtrar. El p-valor solo está disponible '
           'si quedan al menos dos parcelas de cada tratamiento. R² es en muestra.')
st.subheader('Cuatro visualizaciones requeridas')
fig = graficar(filtrado,a,ROOT/'outputs'/'graficas',guardar=False)
st.pyplot(fig,width="stretch")
plt.close(fig)

st.subheader('Decisión inferencial')
if inf:
    st.write(f"Media A: **{inf['media_a']:.3f}** ton/ha · "
             f"Media B: **{inf['media_b']:.3f}** ton/ha · "
             f"Diferencia B-A: **{inf['diferencia']:.3f}** ton/ha")
    st.write(f"Prueba t de Welch: **{inf['t']:.3f}**, "
             f"p unilateral **{inf['p']:.5g}**; "
             f"IC bilateral 95% B-A: **[{inf['ic95_inferior']:.3f}, "
             f"{inf['ic95_superior']:.3f}]** ton/ha")
    if inf['rechazar_h0']:
        st.success('Rechazar H0: evidencia estadística de mayor rendimiento con B en la muestra simulada.')
    else:
        st.info('No rechazar H0: evidencia estadística insuficiente de mejora con B.')
else:
    st.info('Selecciona ambos tratamientos para comparar medias.')

st.subheader('Telemetría filtrada (SQL)')
st.dataframe(filtrado, width="stretch",hide_index=True)
st.download_button('Descargar datos filtrados (CSV)',
                   data=filtrado.to_csv(index=False).encode('utf-8-sig'),
                   file_name='parcelas_filtradas.csv',mime='text/csv')
st.caption('Fuente: simulación determinista del Proyecto Integrador U4. '
           'Sin valoraciones agronómicas reales ni predicción externa validada.')
