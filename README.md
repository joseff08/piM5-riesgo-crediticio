# piM5-riesgo-crediticio
# -->Importante: 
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
