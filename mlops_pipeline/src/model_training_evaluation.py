from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from ft_engineering import generar_datasets_entrenamiento_evaluacion


def build_model(estimator, random_state: int = 42):
    """Instancia y configura un modelo supervisado de forma consistente."""
    model = clone(estimator)
    if "random_state" in model.get_params():
        model.set_params(random_state=random_state)
    return model


def summarize_classification(model, X_test, y_test, model_name: str = "Modelo", threshold: float = 0.5) -> dict:
    """Evalúa un modelo con ROC-AUC, F1, Precision-Recall y métricas de clasificación."""
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
    else:
        y_pred = model.predict(X_test)
        roc_auc = np.nan
        pr_auc = np.nan

    cm = confusion_matrix(y_test, y_pred)

    return {
        "Modelo": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    }


def graficar_modelos(df_resumen: pd.DataFrame, modelos_entrenados: dict, X_test, y_test) -> None:
    """Genera gráficos comparativos de métricas y curvas ROC / Precision-Recall."""
    metricas = ["ROC_AUC", "F1", "PR_AUC", "Precision", "Recall"]
    df_resumen.set_index("Modelo")[metricas].plot(kind="bar", figsize=(10, 4.5))
    plt.title("Comparación de Modelos Supervisados")
    plt.ylabel("Puntaje")
    plt.ylim(0, 1.08)
    plt.xticks(rotation=20)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 4.5))
    for nombre, modelo in modelos_entrenados.items():
        RocCurveDisplay.from_estimator(modelo, X_test, y_test, name=nombre, ax=ax_roc)
        PrecisionRecallDisplay.from_estimator(modelo, X_test, y_test, name=nombre, ax=ax_pr)

    ax_roc.set_title("Curva ROC")
    ax_pr.set_title("Curva Precision-Recall")
    plt.tight_layout()
    plt.show()


def entrenar_y_evaluar(ruta_csv: str | Path, mostrar_graficos: bool = True):
    """Entrena los primeros modelos, genera la tabla resumen y selecciona el mejor."""
    X_train, X_test, y_train, y_test, _ = generar_datasets_entrenamiento_evaluacion(
        ruta_csv=ruta_csv,
        test_size=0.2,
        random_state=42,
    )

    modelos_base = {
        "LogisticRegression": LogisticRegression(
    max_iter=5000,
    solver="liblinear",
    class_weight="balanced",
),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=150, class_weight="balanced", n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=120),
    }

    resultados = []
    modelos_entrenados = {}

    for nombre, estimador in modelos_base.items():
        modelo = build_model(estimador, random_state=42)
        modelo.fit(X_train, y_train)
        modelos_entrenados[nombre] = modelo
        resultados.append(summarize_classification(modelo, X_test, y_test, model_name=nombre))

    df_resumen = (
        pd.DataFrame(resultados)
        .sort_values(by=["PR_AUC", "F1", "ROC_AUC"], ascending=False)
        .reset_index(drop=True)
    )

    if mostrar_graficos:
        graficar_modelos(df_resumen, modelos_entrenados, X_test, y_test)

    mejor_modelo_nombre = df_resumen.loc[0, "Modelo"]
    mejor_modelo = modelos_entrenados[mejor_modelo_nombre]
    return df_resumen, mejor_modelo_nombre, mejor_modelo


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    ruta_datos = base_dir / "Base_de_datos.csv"
    df_resumen, mejor_nombre, _ = entrenar_y_evaluar(ruta_datos, mostrar_graficos=True)
    print(df_resumen.round(4).to_string(index=False))
    print(f"\nMejor modelo seleccionado: {mejor_nombre}")