"""Proyecto integrador Unidad 4 - Análisis y Exploración de Datos (INC-2505).

Ejecutar: python proyecto_integrador_u4.py
Simula telemetría en DuckDB, realiza regresión y prueba t de Welch,
crea cuatro gráficas, CSV, log y reporte PDF, listos para verificar.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Permite guardar gráficas sin requerir ventana interactiva.
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs'
FIGS = OUTPUT / 'graficas'
DB_PATH = ROOT / 'invernadero_u4.duckdb'
ALFA = 0.05
sns.set_theme(style='whitegrid', font_scale=0.93)

# El PDF pide la semilla DuckDB 0.42 y 100 parcelas; NO son datos reales.
SQL_CREACION = """
CREATE OR REPLACE TABLE telemetria_invernadero AS
WITH base AS MATERIALIZED (
    SELECT
        parcela_id,
        ROUND(100.0 + random() * 200.0, 2) AS volumen_riego,
        ROUND(50.0 + random() * 100.0, 2) AS fertilizante_kg,
        CASE WHEN random() < 0.50 THEN 'Tratamiento_A'
             ELSE 'Tratamiento_B' END AS tipo_tratamiento,
        ROUND(18.0 + random() * 14.0, 2) AS temperatura_c,
        ROUND(35.0 + random() * 50.0, 2) AS humedad_suelo_pct,
        (random() * 1.60 - 0.80) AS ruido
    FROM generate_series(1, 100) AS t(parcela_id)
)
SELECT
    parcela_id,
    volumen_riego,
    fertilizante_kg,
    tipo_tratamiento,
    temperatura_c,
    humedad_suelo_pct,
    ROUND(
        5.00 + 0.035 * volumen_riego + 0.020 * fertilizante_kg
        + CASE WHEN tipo_tratamiento = 'Tratamiento_B' THEN 1.80 ELSE 0.0 END
        + ruido, 2
    ) AS rendimiento_ton
FROM base;
"""


def crear_base_duckdb() -> pd.DataFrame:
    """Crear N=100 filas con SQL; guardar base DuckDB en disco y extraer DataFrame."""
    import duckdb

    con = duckdb.connect(str(DB_PATH))
    try:
        # Es importante CONSUMIR el resultado de setseed antes de otra instrucción.
        con.execute('SELECT setseed(0.42);').fetchall()
        con.execute(SQL_CREACION).fetchall()
        # Crear una vista SQL de muestra completa, sin borrar el origen.
        con.execute('CREATE OR REPLACE VIEW vista_parcelas AS SELECT * FROM telemetria_invernadero;').fetchall()
        print('Tablas guardadas en DuckDB:')
        print(con.execute('SHOW TABLES').df().to_string(index=False))
        return con.execute(
            'SELECT * FROM telemetria_invernadero ORDER BY parcela_id'
        ).df()
    finally:
        con.close()


def analizar(df: pd.DataFrame) -> dict:
    """Calcular indicadores para el total o para un subconjunto filtrado."""
    if len(df) < 6:
        raise ValueError('Se requieren al menos 6 parcelas para el ajuste.')
    cols = ['volumen_riego', 'fertilizante_kg']
    nums = ['volumen_riego', 'fertilizante_kg', 'temperatura_c',
            'humedad_suelo_pct', 'rendimiento_ton']
    X = sm.add_constant(df[cols].astype(float), has_constant='add')
    y = df['rendimiento_ton'].astype(float)
    ols = sm.OLS(y, X).fit()
    pron = np.asarray(ols.predict(X))
    resid = np.asarray(y) - pron
    r2 = float(r2_score(y, pron))
    rmse = float(np.sqrt(mean_squared_error(y, pron)))
    corr = df[nums].corr(method='pearson')

    A = df.loc[df['tipo_tratamiento'] == 'Tratamiento_A', 'rendimiento_ton'].astype(float)
    B = df.loc[df['tipo_tratamiento'] == 'Tratamiento_B', 'rendimiento_ton'].astype(float)
    inferencia = None
    if len(A) >= 2 and len(B) >= 2:
        # Hipótesis: H0: media_B - media_A <= 0; H1: > 0.
        prueba = stats.ttest_ind(B, A, equal_var=False, alternative='greater')
        var_b = float(B.var(ddof=1))
        var_a = float(A.var(ddof=1))
        v_b, v_a = var_b / len(B), var_a / len(A)
        error = math.sqrt(v_b + v_a)
        gl = (v_b + v_a) ** 2 / (v_b**2 / (len(B) - 1) + v_a**2 / (len(A) - 1))
        diferencia = float(B.mean() - A.mean())
        tcrit = stats.t.ppf(0.975, df=gl)
        inferencia = {
            'n_a': len(A), 'n_b': len(B),
            'media_a': float(A.mean()), 'media_b': float(B.mean()),
            'diferencia': diferencia, 't': float(prueba.statistic),
            'p': float(prueba.pvalue), 'gl_welch': gl,
            'ic95_inferior': diferencia - tcrit * error,
            'ic95_superior': diferencia + tcrit * error,
            'rechazar_h0': bool(prueba.pvalue < ALFA),
        }
    return {
        'df': df, 'X': X, 'modelo': ols, 'predicciones': pron,
        'residuos': resid, 'correlaciones': corr, 'r2': r2,
        'r2_ajustado': float(ols.rsquared_adj), 'rmse': rmse,
        'inferencia': inferencia,
    }


def graficar(df: pd.DataFrame, analisis: dict, carpeta: Path,
             guardar: bool = True) -> plt.Figure:
    """Panel 2x2 pedido en las páginas 9-10 y 20-22."""
    fig, ax = plt.subplots(2, 2, figsize=(14.4, 9.5))
    fig.patch.set_facecolor('#ffffff')
    fig.suptitle('Proyecto Integrador U4 | Diagnóstico agroindustrial',
                 fontsize=17, weight='bold', y=0.99)

    # Gráfica 1. Pearson (riego, fertilizante, temperatura y rendimiento).
    corr = analisis['correlaciones'].rename(
        index={'volumen_riego':'Riego', 'fertilizante_kg':'Fertilizante',
               'temperatura_c':'Temperatura', 'humedad_suelo_pct':'Humedad suelo',
               'rendimiento_ton':'Rendimiento'},
        columns={'volumen_riego':'Riego', 'fertilizante_kg':'Fertilizante',
                 'temperatura_c':'Temperatura', 'humedad_suelo_pct':'Humedad suelo',
                 'rendimiento_ton':'Rendimiento'})
    sns.heatmap(corr, annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='RdBu_r',
                linewidths=.5, square=False, cbar_kws={'shrink': 0.75},
                annot_kws={'fontsize': 9}, ax=ax[0, 0])
    ax[0,0].set_title('1. Mapa de correlación de Pearson')
    ax[0,0].tick_params(axis='x', rotation=28)
    ax[0,0].tick_params(axis='y', rotation=0)

    # Gráfica 2. Regresión múltiple: corte al promedio del fertilizante.
    sns.scatterplot(data=df, x='volumen_riego', y='rendimiento_ton',
                    hue='tipo_tratamiento', palette={'Tratamiento_A':'#2563eb',
                                                     'Tratamiento_B':'#16a34a'},
                    alpha=0.80, s=45, ax=ax[0, 1])
    x_grid = np.linspace(float(df['volumen_riego'].min()),
                         float(df['volumen_riego'].max()), 100)
    nuevo = pd.DataFrame({
        'const': np.ones(len(x_grid)), 'volumen_riego': x_grid,
        'fertilizante_kg': np.full(len(x_grid), df['fertilizante_kg'].mean())
    })
    pron_ols = analisis['modelo'].get_prediction(nuevo)
    means = np.asarray(pron_ols.predicted_mean)
    ci = np.asarray(pron_ols.conf_int(alpha=ALFA))
    ax[0, 1].plot(x_grid, means, color='#111827', lw=2.0,
                  label='Ajuste OLS, fertilizante medio')
    ax[0, 1].fill_between(x_grid, ci[:, 0], ci[:, 1], color='#6b7280',
                          alpha=0.18, label='IC 95% de la media')
    ax[0, 1].set_title('2. Riego vs. rendimiento (ajuste OLS)')
    ax[0, 1].set_xlabel('Volumen de riego (m³/ha)')
    ax[0, 1].set_ylabel('Rendimiento (ton/ha)')
    ax[0, 1].legend(loc='best', fontsize=7, frameon=True)

    # Gráfica 3. Boxplot para la prueba de hipótesis, medias e IC95% por grupo.
    sns.boxplot(data=df, x='tipo_tratamiento', y='rendimiento_ton',
                order=['Tratamiento_A', 'Tratamiento_B'],
                hue='tipo_tratamiento', dodge=False,
                palette={'Tratamiento_A':'#60a5fa','Tratamiento_B':'#86efac'},
                showfliers=True, width=.48, ax=ax[1,0], legend=False)
    for i, nombre in enumerate(['Tratamiento_A','Tratamiento_B']):
        g = df.loc[df['tipo_tratamiento'] == nombre, 'rendimiento_ton']
        if len(g) >= 2:
            error = stats.sem(g)
            ci = stats.t.interval(0.95, df=len(g)-1, loc=g.mean(), scale=error)
            ax[1,0].errorbar(i, g.mean(), yerr=[[g.mean()-ci[0]],[ci[1]-g.mean()]],
                             fmt='D', color='#111827', capsize=6, markersize=6,
                             label='Media e IC 95%' if i == 0 else None)
    ax[1,0].set_title('3. Comparación de tratamientos (boxplot + IC)')
    ax[1,0].set_xlabel('Tratamiento')
    ax[1,0].set_xticks([0, 1], ['A: tradicional', 'B: bioestimulante'])
    ax[1,0].set_ylabel('Rendimiento (ton/ha)')
    ax[1,0].legend(loc='best', fontsize=8)

    # Gráfica 4. Residuos con densidad normal de referencia.
    res = np.asarray(analisis['residuos'])
    sns.histplot(res, bins='auto', stat='density', kde=True,
                 color='#60a5fa', edgecolor='white', ax=ax[1,1],
                 label='Residuos y KDE')
    sd = float(np.std(res, ddof=1))
    if sd > 0:
        xx = np.linspace(min(res)-1, max(res)+1, 250)
        ax[1,1].plot(xx, stats.norm.pdf(xx, loc=np.mean(res), scale=sd),
                     color='#dc2626', lw=2, label='Normal de referencia')
    ax[1,1].axvline(0, lw=1.3, color='#374151', ls='--')
    ax[1,1].set_title('4. Distribución de los residuos del modelo')
    ax[1,1].set_xlabel('Error observado - predicho (ton/ha)')
    ax[1,1].set_ylabel('Densidad')
    ax[1,1].legend(fontsize=8)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96], h_pad=2.8, w_pad=2.2)
    if guardar:
        carpeta.mkdir(parents=True, exist_ok=True)
        fig.savefig(carpeta / 'panel_cuatro_graficas.png', dpi=170, bbox_inches='tight')
        # Archivos individuales para evidencias y Classroom.
        for i, nombre in enumerate(['01_correlacion_pearson',
                                     '02_riego_y_regresion',
                                     '03_comparacion_tratamientos',
                                     '04_histograma_residuos']):
            subplot = ax[i // 2, i % 2]
            bbox = subplot.get_tightbbox(fig.canvas.get_renderer())
            bbox_inches = bbox.transformed(fig.dpi_scale_trans.inverted()).expanded(1.07, 1.12)
            fig.savefig(carpeta / f'{nombre}.png', dpi=170,
                        bbox_inches=bbox_inches, facecolor='white')
    return fig


def guardar_csv(df: pd.DataFrame, analisis: dict):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    df.to_csv(OUTPUT / 'telemetria_100_parcelas.csv', index=False, encoding='utf-8-sig')
    analisis['correlaciones'].to_csv(OUTPUT / 'matriz_correlacion_pearson.csv',
                                    encoding='utf-8-sig')
    pred = df[['parcela_id','tipo_tratamiento','rendimiento_ton']].copy()
    pred['prediccion_ols'] = analisis['predicciones']
    pred['residuo'] = analisis['residuos']
    pred.to_csv(OUTPUT / 'predicciones_y_residuos.csv', index=False,
                encoding='utf-8-sig')
    ols = analisis['modelo']
    coef = pd.DataFrame({'coeficiente': ols.params,
                         'error_estandar': ols.bse, 't': ols.tvalues,
                         'valor_p': ols.pvalues,
                         'ic95_inferior': ols.conf_int().iloc[:,0],
                         'ic95_superior': ols.conf_int().iloc[:,1]})
    coef.to_csv(OUTPUT / 'coeficientes_regresion.csv', encoding='utf-8-sig')
    df.groupby('tipo_tratamiento')['rendimiento_ton'].agg(
        ['count','mean','std','min','max']).to_csv(
        OUTPUT / 'resumen_tratamientos.csv', encoding='utf-8-sig')
    if analisis['inferencia']:
        pd.DataFrame([analisis['inferencia']]).to_csv(
            OUTPUT / 'prueba_t_ic95.csv', index=False, encoding='utf-8-sig')
    (OUTPUT / 'resumen_ols.txt').write_text(ols.summary().as_text(), encoding='utf-8')
    (OUTPUT / 'consulta_creacion.sql').write_text(
        'SELECT setseed(0.42);\n' + SQL_CREACION + '\n'
        + 'SELECT * FROM telemetria_invernadero ORDER BY parcela_id LIMIT 10;\n',
        encoding='utf-8')


def imprimir_resultados(df: pd.DataFrame, a: dict):
    print('\n' + '='*77)
    print('PROYECTO INTEGRADOR U4: RENDIMIENTO AGRICOLA Y EFICIENCIA DE RIEGO')
    print('Datos SIMULADOS, no provienen de parcelas reales. Semilla DuckDB: 0.42')
    print('='*77)
    print('\nFASE 1: TELEMETRIA SQL | 100 PARCELAS')
    print(df.head(10).to_string(index=False))
    print(f'\nRegistros: {len(df)}; columnas: {len(df.columns)}')
    print('Tratamientos:\n' + df['tipo_tratamiento'].value_counts().to_string())
    print('\nFASE 2: CORRELACION PEARSON')
    print(a['correlaciones'].round(4).to_string())
    print('\nFASE 2: REGRESION OLS (SOLO RIEGO + FERTILIZANTE)')
    print(a['modelo'].summary())
    print(f'R2: {a["r2"]:.4f} | R2 ajustado: {a["r2_ajustado"]:.4f} '
          f'| RMSE: {a["rmse"]:.4f} ton/ha')
    parametros = a['modelo'].params
    print('Ecuacion: Rendimiento = '
          f'{parametros["const"]:.4f} '
          f'{parametros["volumen_riego"]:+.4f} * Riego '
          f'{parametros["fertilizante_kg"]:+.4f} * Fertilizante')
    print('\nFASE 3: PRUEBA T DE WELCH (B > A)')
    r = a['inferencia']
    if r is None:
        print('No hay dos grupos con suficientes observaciones para comparar.')
    else:
        print(f'A: n={r["n_a"]}, media={r["media_a"]:.4f} ton/ha')
        print(f'B: n={r["n_b"]}, media={r["media_b"]:.4f} ton/ha')
        print(f'Diferencia B-A = {r["diferencia"]:+.4f} ton/ha')
        print(f't Welch = {r["t"]:.4f} | gl = {r["gl_welch"]:.2f} '
              f'| p unilateral = {r["p"]:.6g}')
        print(f'IC bilateral 95% diferencia B-A: '
              f'[{r["ic95_inferior"]:.4f}, {r["ic95_superior"]:.4f}] ton/ha')
        if r['rechazar_h0']:
            print('DECISION: RECHAZAR H0; hay evidencia de mayor rendimiento con B.')
        else:
            print('DECISION: NO RECHAZAR H0; evidencia insuficiente de mejora con B.')
    print('\nFASE 4: Panel de 4 graficas guardado en outputs/graficas/')
    print('FASE 5: Dashboard Streamlit disponible con dashboard_u4.py')
    print('NOTA: R2/RMSE fueron calculados sobre datos de entrenamiento. '
          'No demuestran precision predictiva fuera de muestra.')


def crear_reporte(df: pd.DataFrame, a: dict, imagen: Path):
    """Reporte basado en RESULTADOS CALCULADOS en la PC, no cifras inventadas."""
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, Image, PageBreak, KeepTogether)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm

    destino = OUTPUT / 'Reporte_Proyecto_Integrador_U4.pdf'
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MainU4', parent=styles['Title'],
        fontName='Helvetica-Bold', textColor=HexColor('#153b2f'),
        fontSize=18, leading=23, spaceAfter=15, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name='SubU4', parent=styles['Heading2'],
        fontName='Helvetica-Bold', textColor=HexColor('#1c5843'),
        fontSize=11.4, spaceBefore=13, spaceAfter=7))
    styles.add(ParagraphStyle(name='BodyU4', parent=styles['BodyText'],
        fontName='Helvetica', fontSize=9.4, leading=14,
        alignment=TA_JUSTIFY, spaceAfter=8))
    doc = SimpleDocTemplate(str(destino), pagesize=A4, rightMargin=2.1*cm,
                            leftMargin=2.1*cm, topMargin=1.8*cm,
                            bottomMargin=1.8*cm, title='Proyecto integrador U4')
    story=[]
    def p(s): story.append(Paragraph(s, styles['BodyU4']))
    def h(s): story.append(Paragraph(s, styles['SubU4']))
    def tabla(rows, widths=None):
        table=Table(rows, colWidths=widths, repeatRows=1, hAlign='CENTER')
        table.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),HexColor('#215944')),
            ('TEXTCOLOR',(0,0),(-1,0),white),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
            ('FONTNAME',(0,1),(-1,-1),'Helvetica'),
            ('FONTSIZE',(0,0),(-1,-1),8),
            ('BOTTOMPADDING',(0,0),(-1,0),9),
            ('TOPPADDING',(0,0),(-1,0),9),
            ('BOTTOMPADDING',(0,1),(-1,-1),5),
            ('TOPPADDING',(0,1),(-1,-1),5),
            ('GRID',(0,0),(-1,-1),0.45,HexColor('#d2dcd5')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[white,HexColor('#f4f8f5')]),
        ]))
        story.append(table)

    story.append(Paragraph('PROYECTO INTEGRADOR - UNIDAD 4',styles['MainU4']))
    p('<b>Optimización inferencial del rendimiento agrícola y eficiencia de riego en cultivos de invernadero</b>')
    p('Asignatura: Análisis y Exploración de Datos (INC-2505) | Tecnologías: '
      'Python, DuckDB, pandas, SciPy, statsmodels, Matplotlib, seaborn y Streamlit.')
    p('<b>Importante:</b> Este reporte se generó automáticamente a partir de datos '
      'simulados mediante la semilla 0.42. No son mediciones agrícolas reales.')
    h('Objetivo')
    p('Evaluar la asociación del riego y fertilizante con el rendimiento de parcelas '
      'de invernadero, contrastar los tratamientos tradicional (A) y bioestimulante '
      '(B) con inferencia estadística, y comunicar los resultados mediante cuatro '
      'gráficas y un panel interactivo.')
    h('Metodología y variables')
    p('Se simularon 100 parcelas. El riego varía entre 100 y 300 m³/ha; la dosis '
      'de fertilizante entre 50 y 150 kg/ha; el tratamiento se asigna al azar '
      'con probabilidad aproximada de 50% por grupo. La respuesta se construye '
      'con el modelo del PDF: 5 + 0.035 × riego + 0.020 × fertilizante '
      '+ 1.80 si B + ruido uniforme entre -0.8 y 0.8. '
      'Se añadieron temperatura y humedad simuladas como indicadores auxiliares '
      'para el mapa de correlación que pide la página 9.')
    h('Primeros registros de la base SQL')
    cols=['parcela_id','volumen_riego','fertilizante_kg','tipo_tratamiento','rendimiento_ton']
    data=[['Parcela','Riego','Fertil.','Tratamiento','Rend. (ton/ha)']]
    for _, r in df[cols].head(8).iterrows():
        data.append([str(int(r.parcela_id)),f'{r.volumen_riego:.2f}',
                     f'{r.fertilizante_kg:.2f}',
                     'A' if r.tipo_tratamiento=='Tratamiento_A' else 'B',
                     f'{r.rendimiento_ton:.2f}'])
    tabla(data,[2.3*cm,2.8*cm,2.8*cm,3*cm,3.8*cm])
    story.append(PageBreak())
    h('Correlación y regresión lineal múltiple')
    p('Se utilizó la matriz de Pearson y un modelo OLS con dos predictores: '
      'volumen de riego y fertilizante. El tratamiento no se incluye en esa '
      'regresión porque la guía establece explícitamente esos dos predictores; '
      'se analiza por separado en la comparación de medias.')
    ols=a['modelo']
    tabla([['Métrica','Resultado'],
           ['R²', f'{a["r2"]:.4f} ({a["r2"]*100:.2f} %)'],
           ['R² ajustado', f'{a["r2_ajustado"]:.4f} ({a["r2_ajustado"]*100:.2f} %)'],
           ['RMSE',f'{a["rmse"]:.4f} ton/ha'],
           ['Valor p riego', f'{ols.pvalues["volumen_riego"]:.3e}'],
           ['Valor p fertilizante',f'{ols.pvalues["fertilizante_kg"]:.3e}']],
          [6*cm,7*cm])
    p('Ecuación ajustada: rendimiento = '
      f'{ols.params["const"]:.4f} '
      f'{ols.params["volumen_riego"]:+.4f} (riego) '
      f'{ols.params["fertilizante_kg"]:+.4f} (fertilizante).')
    h('Prueba t y decisión inferencial')
    inf=a['inferencia']
    if inf:
        p('Hipótesis: H0: la media del Tratamiento B no excede a la del A; '
          'H1: la media B es superior. Se aplicó t de Welch unilateral, '
          'alfa=0.05, y se calculó un intervalo bilateral del 95% para B-A.')
        tabla([['Indicador','Resultado'],
               ['Muestra A / B', f'{inf["n_a"]} / {inf["n_b"]}'],
               ['Media A / Media B',f'{inf["media_a"]:.3f} / {inf["media_b"]:.3f} ton/ha'],
               ['Diferencia B-A',f'{inf["diferencia"]:.3f} ton/ha'],
               ['t de Welch',f'{inf["t"]:.4f}'],
               ['p unilateral',f'{inf["p"]:.3e}'],
               ['IC 95% (B-A)',f'[{inf["ic95_inferior"]:.3f}, {inf["ic95_superior"]:.3f}] ton/ha']],
              [6*cm,7*cm])
        if inf['rechazar_h0']:
            p('<b>Veredicto:</b> se rechaza H0. Los datos simulados muestran '
              'evidencia estadística de mayor rendimiento con el bioestimulante B. '
              'La decisión de inversión real requeriría datos observados y un '
              'estudio económico adicional.')
        else:
            p('<b>Veredicto:</b> no se rechaza H0. La muestra simulada no aporta '
              'evidencia estadística suficiente de aumento del rendimiento con B.')
    story.append(PageBreak())
    story.append(Paragraph('PANEL DE RESULTADOS',styles['MainU4']))
    story.append(Image(str(imagen),width=17.0*cm,height=11.25*cm))
    p('El mapa de calor facilita identificar asociaciones; el diagrama de '
      'dispersión contiene una línea de regresión múltiple para el fertilizante '
      'promedio, con IC de la respuesta media. El boxplot permite comparar '
      'tratamientos y el histograma muestra la distribución de residuos.')
    h('Conclusión')
    p(f'Con 100 observaciones simuladas, el modelo con dos predictores alcanzó '
      f'un R² ajustado de {a["r2_ajustado"]*100:.2f}% y un RMSE de '
      f'{a["rmse"]:.3f} ton/ha. '
      + ('La prueba t unilateral detectó una diferencia estadísticamente significativa '
         'a favor de B.' if inf and inf['rechazar_h0'] else
         'La prueba t unilateral no encontró evidencia suficiente de mejora con B.')
      + ' Los resultados sirven como ejercicio de inferencia y no son una '
      'validación agronómica ni una evaluación predictiva independiente.')
    h('Archivos de evidencia')
    p('Base persistente invernadero_u4.duckdb, tablas CSV, resumen OLS, '
      'resultado de prueba t, archivo LOG, cuatro PNG individuales y panel PNG. '
      'La aplicación dashboard_u4.py permite filtrar los registros.')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8)
        canvas.setFillColor(HexColor('#637469'))
        canvas.drawString(2.1*cm,1.15*cm,'Proyecto Integrador U4 | Datos simulados')
        canvas.drawRightString(19.1*cm,1.15*cm,str(doc.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return destino


class DobleSalida:
    def __init__(self, *destinos): self.destinos=destinos
    def write(self, s):
        for out in self.destinos: out.write(s)
    def flush(self):
        for out in self.destinos: out.flush()


def ejecutar():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    FIGS.mkdir(parents=True,exist_ok=True)
    log=OUTPUT/'resultados_proyecto_u4.log'
    with log.open('w',encoding='utf-8') as out:
        with redirect_stdout(DobleSalida(sys.stdout,out)):
            df=crear_base_duckdb()
            a=analizar(df)
            guardar_csv(df,a)
            imprimir_resultados(df,a)
            fig=graficar(df,a,FIGS)
            plt.close(fig)
            informe=crear_reporte(df,a,FIGS/'panel_cuatro_graficas.png')
            print('\nARCHIVOS CREADOS:')
            print(f' Base: {DB_PATH.name}')
            print(f' Reporte: {informe.relative_to(ROOT)}')
            print(' LOG: outputs/resultados_proyecto_u4.log')
            print(' CSV: outputs/telemetria_100_parcelas.csv, correlacion, coeficientes, prueba t')
            print(' Graficas: outputs/graficas/panel_cuatro_graficas.png')
            print('\nPROYECTO U4 FINALIZADO CORRECTAMENTE.')


if __name__=='__main__':
    try:
        ejecutar()
    except Exception as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        raise
