from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
import pandas as pd
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "mlops_pipeline" / "artifacts" / "modelo_riesgo.joblib"

app = FastAPI(
    title="API Riesgo Crediticio - Pago a Tiempo",
    description="Servicio de inferencia para predecir Pago_atiempo.",
    version="1.0.0",
)


class ClienteCredito(BaseModel):
    tipo_credito: int = Field(..., ge=0)
    capital_prestado: float = Field(..., gt=0)
    plazo_meses: int = Field(..., gt=0)
    edad_cliente: int = Field(..., ge=18, le=100)
    salario_cliente: float = Field(..., ge=0)
    total_otros_prestamos: float = Field(0.0, ge=0)
    cuota_pactada: float = Field(..., ge=0)
    puntaje: float = Field(0.0)
    puntaje_datacredito: float = Field(0.0)
    cant_creditosvigentes: int = Field(0, ge=0)
    huella_consulta: int = Field(0, ge=0)
    saldo_mora: float = Field(0.0, ge=0)
    saldo_total: float = Field(0.0, ge=0)
    saldo_principal: float = Field(0.0, ge=0)
    saldo_mora_codeudor: float = Field(0.0, ge=0)
    creditos_sectorFinanciero: int = Field(0, ge=0)
    creditos_sectorCooperativo: int = Field(0, ge=0)
    creditos_sectorReal: int = Field(0, ge=0)
    promedio_ingresos_datacredito: float = Field(0.0, ge=0)
    tipo_laboral: str = Field("Empleado")
    tendencia_ingresos: str = Field("Estable")


def cargar_modelo():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


MODELO = cargar_modelo()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelo_cargado": MODELO is not None,
    }


@app.post("/predict")
def predict(cliente: ClienteCredito):
    if MODELO is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo no encontrado en '{MODEL_PATH}'. Guarda el modelo entrenado antes de consultar /predict.",
        )

    df_input = pd.DataFrame([cliente.model_dump()])
    prediccion = int(MODELO.predict(df_input)[0])
    resultado = {"pago_atiempo_predicho": prediccion}

    if hasattr(MODELO, "predict_proba"):
        probabilidad = float(MODELO.predict_proba(df_input)[0][1])
        resultado["probabilidad_pago_atiempo"] = round(probabilidad, 4)

    return resultado