# Informe: códigos postales Norte/Sur

## Objetivo
Clasificar registros postales simulados como Norte o Sur usando un SVM lineal y comparar el resultado con Regresión Logística.

## Datos y método
Se generaron 800 registros sintéticos con NumPy. Las variables son el número de zona (100–999) y la distancia simulada al límite regional (km). La etiqueta se genera mediante una regla didáctica con 6% de ruido; no representa el mapa postal real del Ecuador. Se separó 75% para entrenamiento y 25% para prueba, conservando la proporción de clases. GridSearchCV seleccionó C entre 0.1, 1 y 10 mediante validación cruzada estratificada de 5 pliegues, maximizando F1 macro.

## Resultados en el conjunto de prueba
| Modelo | Accuracy | Precisión macro | Recall macro | F1 macro | C elegido |
|---|---:|---:|---:|---:|---:|
| Regresion Logistica | 0.945 | 0.946 | 0.945 | 0.945 | 10 |
| SVM lineal | 0.935 | 0.935 | 0.935 | 0.935 | 0.1 |

### Matriz de confusión: Regresion Logistica
Filas = clase real (Norte, Sur); columnas = predicción (Norte, Sur).

```text
[[92  8]
 [ 3 97]]
```

### Matriz de confusión: SVM lineal
Filas = clase real (Norte, Sur); columnas = predicción (Norte, Sur).

```text
[[92  8]
 [ 5 95]]
```

## Frontera de decisión
La imagen `frontera_decision.png` muestra la región que el SVM lineal asigna a cada clase según el número de zona y la distancia al límite. Los puntos son los registros de prueba; la franja de ruido explica parte de los errores.

![Frontera de decisión del SVM lineal](frontera_decision.png)

## Demostración y conclusión
El programa permite ingresar una zona y una distancia para recibir la clasificación Norte/Sur y una recomendación operativa de revisión. Los modelos aprenden una separación útil para los datos simulados; la evaluación no debe interpretarse como precisión postal real. Para uso real habría que reemplazar el generador por registros geográficos verificados.
