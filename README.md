# Predicción del rendimiento agrícola — Aprendizaje supervisado

Proyecto modular que adapta la predicción de `hg/ha_yield` a los requisitos de Regresión Logística, SVM, evaluación y validación cruzada. Conserva el objetivo numérico original y deriva además una tarea de clasificación en tres niveles.

## 1. Datos y ejecución

1. Descarga el conjunto de [Crop Yield Prediction de Kaggle](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) y coloca `yield_df.csv` en `archive/yield_df.csv`. El CSV no está incluido en esta carpeta.
2. En PowerShell, desde la carpeta del proyecto:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python main.py
   ```

   Si no deseas activar el entorno, usa `.venv\Scripts\python.exe` en lugar de `python`.
3. Opcionalmente, `python main.py --download` descarga los datos usando Kaggle CLI y credenciales configuradas.

## 2. Dataset y tareas

Se utilizan las variables `Area`, `Item`, `Year`, lluvia, pesticidas y temperatura para predecir `hg/ha_yield`.

- **Regresión numérica:** mantiene el rendimiento en hectogramos por hectárea como objetivo continuo.
- **Clasificación supervisada:** crea las clases `Bajo`, `Medio` y `Alto`. Los cortes de terciles se calculan exclusivamente con el conjunto de entrenamiento y se aplican al test, evitando fuga de información. Las clases describen la posición relativa del rendimiento dentro de este conjunto, no umbrales agronómicos universales.

## 3. Preprocesamiento

El programa separa train/test antes de ajustar transformaciones (80/20, semilla 42). En cada pliegue, el pipeline aprende la imputación por mediana para variables numéricas, la imputación por moda y One-Hot Encoding para variables categóricas, la ingeniería de atributos lluvia × temperatura y pesticidas/(|lluvia|+1), y el escalado numérico. Las categorías nuevas se toleran mediante `handle_unknown='ignore'`.

## 4. Entrenamiento y selección

La validación cruzada usa hasta 5 pliegues, exclusivamente en train. Grid Search selecciona los parámetros dentro de cada CV.

### Clasificación

- **Regresión Logística:** optimiza sus coeficientes con regularización y compara `C` en una búsqueda de parámetros.
- **SVM de clasificación (SVC):** compara kernel lineal, polinomial y RBF, así como `C`.
- El criterio de selección es **Accuracy** promedio en CV. El modelo ganador se evalúa una sola vez en test.

### Regresión

- **Regresión lineal por gradiente:** `SGDRegressor` minimiza el error cuadrático mediante descenso de gradiente y compara su regularización.
- **SVR:** compara kernels lineal y RBF, `C` y `epsilon`.
- Se incluye un baseline de mediana. La selección usa RMSE promedio en CV; la evaluación final reporta MAE y RMSE en las unidades originales `hg/ha`.

## 5. Evaluación y visualizaciones

La clasificación reporta Accuracy y matriz de confusión en test. La frontera SVM se muestra en una proyección PCA de dos componentes ajustada con train; es una visualización ilustrativa de alta dimensión y no reemplaza las métricas del pipeline completo. La regresión reporta MAE y RMSE en test.

Al ejecutar `main.py`, se generan:

- `outputs/eda/`: tablas y gráficos exploratorios calculados solo sobre train.
- `outputs/comparacion_regresion_cv.csv` y `outputs/metricas_regresion_test.csv`.
- `outputs/metricas_clasificacion.json`, `outputs/matriz_confusion_test.csv` y `outputs/matriz_confusion_test.png`.
- `outputs/frontera_decision_pca.png` y `outputs/resumen_resultados.json`.
- Predicciones de test y modelos serializados para ambas tareas.

## 6. Interpretación y alcance

No se anticipan métricas ni conclusiones sin ejecutar con el CSV real. El conjunto agrega observaciones por país, cultivo y año; un split aleatorio mide rendimiento en registros similares y no demuestra generalización a países o años futuros. Si el uso requiere pronósticos de años futuros, hace falta una evaluación temporal definida para ese objetivo.
