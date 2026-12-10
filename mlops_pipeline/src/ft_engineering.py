from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

TARGET_COL = "Pago_atiempo"
ORDEN_TENDENCIA = ["Decreciente", "Estable", "Creciente"]


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Estandariza nulos y limpia valores inválidos antes de separar train/test."""
    df_clean = df.copy()

    valores_nulos = ["", " ", "NA", "N/A", "na", "n/a", "null", "NULL", "None", "?", "-", "nan", "NaN"]
    df_clean = df_clean.replace(valores_nulos, np.nan)
    df_clean = df_clean.drop_duplicates()

    # Si existe fecha_prestamo, extraemos componentes básicos y quitamos la fecha cruda
    if "fecha_prestamo" in df_clean.columns:
        fechas = pd.to_datetime(df_clean["fecha_prestamo"], errors="coerce")
        df_clean["anio_prestamo"] = fechas.dt.year
        df_clean["mes_prestamo"] = fechas.dt.month
        df_clean = df_clean.drop(columns=["fecha_prestamo"])

    # Limpiar tendencia_ingresos para dejar solo valores ordinales válidos o NaN
    if "tendencia_ingresos" in df_clean.columns:
        df_clean["tendencia_ingresos"] = df_clean["tendencia_ingresos"].where(
            df_clean["tendencia_ingresos"].isin(ORDEN_TENDENCIA),
            np.nan,
        )

    # Asegurar que tipo_credito sea categórica nominal
    if "tipo_credito" in df_clean.columns:
        df_clean["tipo_credito"] = df_clean["tipo_credito"].astype("object")

    return df_clean


def crear_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea variables derivadas sencillas y evita divisiones por cero."""
    df_feat = df.copy()

    if {"cuota_pactada", "salario_cliente"}.issubset(df_feat.columns):
        df_feat["ratio_cuota_salario"] = np.where(
            df_feat["salario_cliente"] > 0,
            df_feat["cuota_pactada"] / df_feat["salario_cliente"],
            np.nan,
        )

    return df_feat


def construir_preprocessor(
    numeric_cols: list[str],
    categoric_cols: list[str],
    ordinal_cols: list[str],
) -> ColumnTransformer:
    """Construye el ColumnTransformer con numeric, categoric y categoric ordinales."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categoric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[ORDEN_TENDENCIA] * len(ordinal_cols),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_cols),
            ("categoric", categoric_transformer, categoric_cols),
            ("categoric ordinales", ordinal_transformer, ordinal_cols),
        ],
        remainder="drop",
    )


def generar_datasets_entrenamiento_evaluacion(
    ruta_csv: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Genera y retorna los conjuntos de entrenamiento y evaluación."""
    df_raw = pd.read_csv(ruta_csv)
    df_clean = limpiar_datos(df_raw)
    df_feat = crear_features(df_clean)

    y = df_feat[TARGET_COL].astype(int)
    X = df_feat.drop(columns=[TARGET_COL])

    ordinal_cols = [c for c in ["tendencia_ingresos"] if c in X.columns]
    categoric_cols = [
        c for c in ["tipo_credito", "tipo_laboral"] if c in X.columns and c not in ordinal_cols
    ]
    numeric_cols = [c for c in X.columns if c not in set(categoric_cols + ordinal_cols)]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = construir_preprocessor(numeric_cols, categoric_cols, ordinal_cols)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    return X_train, X_test, y_train, y_test, preprocessor