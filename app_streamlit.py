from pathlib import Path
import sys
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "mlops_pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from model_monitoring import detectar_data_drift, graficar_drift_variable, simular_datos_actuales

st.set_page_config(page_title="Monitoreo de Data Drift - Riesgo Crediticio", layout="wide")
st.title("Monitoreo y Detección de Data Drift — Riesgo Crediticio")
st.write("Visualización comparativa entre datos de referencia y datos recientes para detectar cambios de distribución.")

ruta_csv = BASE_DIR / "Base_de_datos.csv"
df_base = pd.read_csv(ruta_csv)

with st.sidebar:
    st.header("Configuración de monitoreo")
    frac_ref = st.slider("Proporción de referencia", min_value=0.5, max_value=0.8, value=0.7, step=0.05)
    factor_drift = st.slider("Factor de simulación de drift", min_value=1.0, max_value=2.0, value=1.3, step=0.05)
    psi_umbral = st.slider("Umbral PSI de alerta", min_value=0.10, max_value=0.50, value=0.20, step=0.05)
    archivo_subido = st.file_uploader("Cargar CSV actual (opcional)", type=["csv"])

df_ref = df_base.sample(frac=frac_ref, random_state=42)

if archivo_subido is not None:
    df_cur = pd.read_csv(archivo_subido)
else:
    df_cur = simular_datos_actuales(df_base, semilla=42, factor_drift=factor_drift)

reporte_drift = detectar_data_drift(df_ref, df_cur, psi_umbral=psi_umbral)

col1, col2, col3 = st.columns(3)
col1.metric("Registros de referencia", f"{len(df_ref):,}")
col2.metric("Registros actuales", f"{len(df_cur):,}")
col3.metric("Variables con drift", f"{int(reporte_drift['Drift_Detectado'].sum())} / {len(reporte_drift)}")

st.subheader("Tabla de diagnóstico de Data Drift")
st.dataframe(reporte_drift, use_container_width=True)

st.subheader("Exploración visual por variable")
vars_disponibles = reporte_drift["Variable"].tolist()
var_seleccionada = st.selectbox("Selecciona una variable", options=vars_disponibles)

fig = graficar_drift_variable(df_ref, df_cur, var_seleccionada)
st.pyplot(fig)