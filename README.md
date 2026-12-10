# piM5-riesgo-crediticio - Josefina Ballay DSPT09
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

## Avance 3 — Monitoreo, Detección de Data Drift y Tablero en Streamlit

En esta etapa se cerró el flujo operativo del pipeline incorporando el monitoreo estadístico de estabilidad de variables, una interfaz interactiva para la exploración visual del *data drift* y la documentación integral del proyecto, manteniendo el desarrollo en la rama 'developer' y su integración hacia 'main'.

### 1. Caso de negocio y principales hallazgos
* **Objetivo del negocio:** evaluar el riesgo crediticio sobre 'Base_de_datos.csv' (10.763 registros y 23 variables) para anticipar el cumplimiento de pago ('Pago_atiempo') y respaldar decisiones de originación y seguimiento de cartera.
* **Desbalanceo de clases:** la variable objetivo 'Pago_atiempo' presenta una marcada asimetría (~95,25 % en clase '1' frente a ~4,75 % en clase '0'), por lo que la evaluación y el seguimiento se apoyan en métricas adecuadas como **ROC-AUC**, **F1** y **Precision-Recall** ('PR_AUC').
* **Calidad y consistencia de datos:** a lo largo del pipeline se abordaron valores faltantes concentrados en ingresos y saldos, además de valores inválidos en 'tendencia_ingresos', asegurando transformaciones limpias y libres de fuga de información (*data leakage*) mediante 'ft_engineering.py'.
* **Importancia del monitoreo:** el seguimiento continuo de las distribuciones permite detectar desplazamientos en variables financieras o de perfil antes de que afecten el desempeño del modelo en producción.

### 2. Monitoreo y detección de Data Drift ('mlops_pipeline/src/model_monitoring.py')
* **Métricas estadísticas implementadas:**
  * **PSI (*Population Stability Index*):** cuantifica el cambio en la distribución por cuantiles tanto en variables numéricas como en variables categóricas.
  * **Test de Kolmogorov-Smirnov ('ks_2samp'):** evalúa diferencias significativas entre la distribución de referencia y la actual en variables numéricas mediante estadístico 'KS' y *p-value*.
* **Diagnóstico y simulación:** generación de una tabla resumen ordenada por alertas detectadas ('Drift_Detectado') según umbrales configurables ('psi_umbral' y 'ks_alpha'), junto con funciones para simular desplazamientos en lotes actuales y graficar comparativas de densidad o proporciones por variable.

### 3. Aplicación interactiva en Streamlit ('app_streamlit.py')
* **Controles dinámicos:** configuración desde la barra lateral de la proporción de datos de referencia, el factor de simulación de *drift* y el umbral PSI de alerta, además de la opción de cargar un archivo '.csv' externo.
* **Visualización del monitoreo:** indicadores ejecutivos (registros de referencia, registros actuales y total de variables con *drift*), tabla diagnóstica completa y gráficos comparativos por variable seleccionada.

### 4. Flujo reproducible y ejecución
1. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt

## Avance 4: Despliegue con FastAPI y Docker

Se implementó y validó el despliegue del modelo de clasificación de riesgo crediticio ('Pago_atiempo') mediante una API REST con **FastAPI** y contenedorización con **Docker**.

### Componentes implementados
- **API de inferencia ('mlops_pipeline/src/model_deploy.py'):** expone los endpoints '/health' (verificación del estado del servicio) y '/predict' (predicción sobre nuevas solicitudes), y genera la documentación interactiva en '/docs'.
- **Contenedorización ('Dockerfile' y 'requirements.txt'):** define el entorno sobre 'python:3.11-slim', instala las dependencias necesarias del proyecto, copia la estructura modular ('mlops_pipeline'), la aplicación ('app_streamlit.py') y los datos, y levanta Uvicorn en el puerto '8000'.

### Ejecución y validación local
1. Construir la imagen desde la raíz del proyecto:
   ```bash
   docker build -t riesgo-crediticio-api .
