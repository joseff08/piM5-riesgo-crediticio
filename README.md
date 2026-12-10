# piM5-riesgo-crediticio
> **Importante:**
* Tanto algunos archivos generados de manera local como los commits y el reflejo en GitHub de la exportación al repositorio mantienen una fecha crítica comprendida en la semana de entrega, ya que me ví en una situación particular de tener que cambiar de computadora en el fin de semana previo por cuestiones personales laborales; por tanto, me llevó tiempo recuperar el trabajo avanzado, incluso tuve que comenzar algunos de cero para mayor comodidad, como por ejemplo el repositorio en GitHub. Dejo esto en claro, para una mayor transparencia y que se dé a entender el por qué de las fechas de carga de los archivos. Desde ya, gracias por la comprensión.
* Ahora sí, paso a explicar el recorrido del Proyecto INtegrador M5:
 

# Riesgo Crediticio

## Objetivos del Avance 1 (V1.0.1)
* Establecer la estructura de carpetas del proyecto y el control de versiones en Git y GitHub.
* Configurar el entorno virtual y documentar dependencias en 'requirements.txt';
* Implementar la carga inicial de datos en 'Cargar_datos.ipynb' y el análisis exploratorio en 'comprension_eda.ipynb' (calidad de datos, nulos, tipos, distribuciones, relaciones y hallazgos iniciales).

## Estructura del proyecto
* 'mlops_pipeline/src/Cargar_datos.ipynb': carga y revisión inicial del dataset ('Base_de_datos.csv').
* 'mlops_pipeline/src/comprension_eda.ipynb': limpieza inicial, exploración univariable, bivariable, multivariable y conclusiones.
* 'mlops_pipeline/src/': módulos base del pipeline ('ft_engineering.py', 'model_training_evaluation.py', 'model_deploy.py', 'model_monitoring.py').
* 'requirements.txt': dependencias del entorno Python.
* '.gitignore': exclusión de entornos virtuales, archivos con info sensible y caché.

## Entorno y ejecución
Crear y activar el entorno virtual ('.venv') e instalar dependencias:
    " pip install -r requirements.txt"


## Avance 2 — Ingeniería de Características, Modelamiento y Evaluación ('V1.1.0' / 'V1.0.1')

En esta etapa construí la preparación de variables para el modelado y se entrenaron y evaluaron los primeros clasificadores supervisados sobre 'Base_de_datos.csv' (variable objetivo 'Pago_atiempo'), manteniendo el flujo de trabajo en 'developer' y su integración hacia 'main'.

### 1. Ingeniería de características ('mlops_pipeline/src/ft_engineering.py' — 'V1.1.0')
* **Limpieza y normalización:** estandarización de nulos encubiertos, eliminación de duplicados, tratamiento de 'fecha_prestamo' y depuración de valores inválidos en 'tendencia_ingresos' para conservar el orden categórico ('Decreciente', 'Estable', 'Creciente') o imputar faltantes.
* **Variables derivadas:** incorporación de características financieras (como 'ratio_cuota_salario' con control de división por cero) evitando fuga de información.
* **Partición estratificada:** división en conjuntos de entrenamiento y evaluación ('train_test_split' con 'stratify=y') para respetar el desbalanceo de 'Pago_atiempo'.
* **Pipeline con 'ColumnTransformer':**
  * 'numeric': imputación con 'SimpleImputer(strategy="median")'.
  * 'categoric': imputación con 'SimpleImputer(strategy="most_frequent")' y codificación con 'OneHotEncoder(handle_unknown="ignore")'.
  * 'categoric ordinales': imputación con 'SimpleImputer(strategy="most_frequent")' y codificación con 'OrdinalEncoder' respetando el orden de categorías.
* **Salida:** retorno de los conjuntos de datos de entrenamiento y evaluación listos para el entrenamiento.

### 2. Modelamiento y evaluación ('mlops_pipeline/src/model_training_evaluation.py' — 'V1.0.1')
* **Funciones reutilizables:**
  * 'build_model': estandariza la instanciación y configuración de los estimadores supervisados.
  * 'summarize_classification': calcula métricas clave para clasificación binaria desbalanceada, incluyendo **ROC-AUC**, **F1** y **Precision-Recall** ('PR_AUC'), junto con *Accuracy*, *Precision*, *Recall* y matriz de confusión.
* **Comparación y selección del modelo:** entrenamiento de múltiples modelos supervisados, generación de tabla resumen y gráficos comparativos de métricas y curvas, y selección justificada del modelo de mejor performance.
