from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calcular_psi(ref_serie: pd.Series, cur_serie: pd.Series, bins: int = 10) -> float:
    """Calcula el Population Stability Index (PSI) entre dos series."""
    ref = pd.to_numeric(ref_serie, errors="coerce").dropna()
    cur = pd.to_numeric(cur_serie, errors="coerce").dropna()

    if len(ref) == 0 or len(cur) == 0:
        return np.nan

    quantiles = np.linspace(0, 1, bins + 1)
    cut_points = np.unique(np.quantile(ref, quantiles))
    if len(cut_points) < 3:
        return 0.0

    cut_points[0] = -np.inf
    cut_points[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=cut_points)
    cur_counts, _ = np.histogram(cur, bins=cut_points)

    ref_pct = np.clip(ref_counts / len(ref), 1e-6, None)
    cur_pct = np.clip(cur_counts / len(cur), 1e-6, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def detectar_data_drift(
    df_referencia: pd.DataFrame,
    df_actual: pd.DataFrame,
    columnas: list[str] | None = None,
    psi_umbral: float = 0.20,
    ks_alpha: float = 0.05,
) -> pd.DataFrame:
    """Evalúa data drift variable por variable mediante PSI y test KS."""
    if columnas is None:
        columnas = [c for c in df_referencia.columns if c in df_actual.columns and c != "Pago_atiempo"]

    filas = []
    for col in columnas:
        s_ref = df_referencia[col]
        s_cur = df_actual[col]

        if pd.api.types.is_numeric_dtype(s_ref) and pd.api.types.is_numeric_dtype(s_cur):
            ref_clean = s_ref.dropna()
            cur_clean = s_cur.dropna()
            psi = calcular_psi(ref_clean, cur_clean)
            ks_stat, p_val = ks_2samp(ref_clean, cur_clean) if (len(ref_clean) > 0 and len(cur_clean) > 0) else (np.nan, np.nan)

            drift_detectado = bool(
                (pd.notna(psi) and psi >= psi_umbral) or (pd.notna(p_val) and p_val < ks_alpha)
            )
            filas.append({
                "Variable": col,
                "Tipo": "Numérica",
                "PSI": round(psi, 4) if pd.notna(psi) else np.nan,
                "KS_Stat": round(float(ks_stat), 4) if pd.notna(ks_stat) else np.nan,
                "KS_p_value": round(float(p_val), 4) if pd.notna(p_val) else np.nan,
                "Media_Ref": round(float(ref_clean.mean()), 2) if len(ref_clean) > 0 else np.nan,
                "Media_Actual": round(float(cur_clean.mean()), 2) if len(cur_clean) > 0 else np.nan,
                "Drift_Detectado": drift_detectado,
            })
        else:
            ref_dist = s_ref.fillna("Sin_Dato").value_counts(normalize=True)
            cur_dist = s_cur.fillna("Sin_Dato").value_counts(normalize=True)
            categorias = ref_dist.index.union(cur_dist.index)
            p_ref = np.clip(ref_dist.reindex(categorias, fill_value=0).values, 1e-6, None)
            p_cur = np.clip(cur_dist.reindex(categorias, fill_value=0).values, 1e-6, None)
            psi_cat = float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))
            drift_detectado = bool(psi_cat >= psi_umbral)

            filas.append({
                "Variable": col,
                "Tipo": "Categórica",
                "PSI": round(psi_cat, 4),
                "KS_Stat": np.nan,
                "KS_p_value": np.nan,
                "Media_Ref": np.nan,
                "Media_Actual": np.nan,
                "Drift_Detectado": drift_detectado,
            })

    return pd.DataFrame(filas).sort_values(by=["Drift_Detectado", "PSI"], ascending=[False, False]).reset_index(drop=True)


def simular_datos_actuales(df_base: pd.DataFrame, semilla: int = 42, factor_drift: float = 1.25) -> pd.DataFrame:
    """Genera un dataset actual simulado con desplazamiento en variables clave para probar alertas."""
    rng = np.random.default_rng(semilla)
    df_sim = df_base.sample(frac=0.4, random_state=semilla).copy()

    if "capital_prestado" in df_sim.columns:
        df_sim["capital_prestado"] = df_sim["capital_prestado"] * factor_drift
    if "cuota_pactada" in df_sim.columns:
        df_sim["cuota_pactada"] = df_sim["cuota_pactada"] * factor_drift
    if "saldo_mora" in df_sim.columns:
        df_sim["saldo_mora"] = pd.to_numeric(df_sim["saldo_mora"], errors="coerce").fillna(0) * factor_drift
    if "tipo_laboral" in df_sim.columns:
        mask = rng.random(len(df_sim)) < 0.25
        df_sim.loc[mask, "tipo_laboral"] = "Independiente"

    return df_sim


def graficar_drift_variable(df_ref: pd.DataFrame, df_cur: pd.DataFrame, columna: str):
    """Genera gráfico comparativo entre referencia y datos actuales para una columna."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if pd.api.types.is_numeric_dtype(df_ref[columna]):
        ax.hist(df_ref[columna].dropna(), bins=25, alpha=0.6, density=True, label="Referencia")
        ax.hist(df_cur[columna].dropna(), bins=25, alpha=0.6, density=True, label="Actual")
        ax.set_ylabel("Densidad")
    else:
        comp = pd.DataFrame({
            "Referencia": df_ref[columna].fillna("Sin_Dato").value_counts(normalize=True),
            "Actual": df_cur[columna].fillna("Sin_Dato").value_counts(normalize=True),
        }).fillna(0)
        comp.plot(kind="bar", ax=ax)
        ax.set_ylabel("Proporción")

    ax.set_title(f"Comparación de distribución: {columna}")
    ax.set_xlabel(columna)
    ax.legend()
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    df_base = pd.read_csv(base_dir / "Base_de_datos.csv")
    df_ref = df_base.sample(frac=0.7, random_state=42)
    df_cur = simular_datos_actuales(df_base, semilla=42, factor_drift=1.3)

    reporte = detectar_data_drift(df_ref, df_cur)
    print(reporte.head(10).to_string(index=False))
    print(f"\nVariables con drift detectado: {reporte['Drift_Detectado'].sum()} de {len(reporte)}")