"""Mini proyecto 4: clasificación simulada de códigos postales Norte/Sur.

Pipeline: simulación con NumPy, carga con pandas, partición estratificada,
validación cruzada para elegir C y comparación de Regresión Logística y SVM lineal.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

BASE = Path(__file__).resolve().parent
OUT = BASE / "resultados"
SEED = 42


def crear_dataset(n=800, semilla=SEED):
    """Crea datos ficticios: zona postal de 3 dígitos y distancia al límite (km).

    La etiqueta se simula con una regla didáctica y un 6% de ruido para representar
    registros ambiguos. No son datos postales oficiales del Ecuador.
    """
    rng = np.random.default_rng(semilla)
    zona = rng.integers(100, 1000, size=n)
    distancia = np.clip(rng.normal(240, 125, size=n), 5, 600)
    score = 560 - zona + 0.35 * (distancia - 240)
    norte = score > 0
    ruido = rng.random(n) < 0.06
    norte = np.logical_xor(norte, ruido)
    return pd.DataFrame({"zona_postal": zona, "distancia_limite_km": distancia.round(1),
                         "provincia": np.where(norte, "Norte", "Sur")})


def evaluar(y_real, y_pred):
    return {"accuracy": float(accuracy_score(y_real, y_pred)),
            "precision_macro": float(precision_score(y_real, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_real, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_real, y_pred, average="macro", zero_division=0)),
            "matriz_confusion": confusion_matrix(y_real, y_pred, labels=["Norte", "Sur"]).tolist()}


def ejecutar():
    OUT.mkdir(exist_ok=True)
    df = crear_dataset()
    df.to_csv(OUT / "datos_simulados.csv", index=False, encoding="utf-8-sig")
    X = df[["zona_postal", "distancia_limite_km"]]
    y = df["provincia"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
        random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    modelos = {
        "Regresion Logistica": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            {"logisticregression__C": [0.1, 1, 10]}),
        "SVM lineal": (make_pipeline(StandardScaler(), SVC(kernel="linear")),
            {"svc__C": [0.1, 1, 10]})}
    resultados, entrenados = {}, {}
    for nombre, (pipeline, parametros) in modelos.items():
        busqueda = GridSearchCV(pipeline, parametros, cv=cv, scoring="f1_macro", n_jobs=-1)
        busqueda.fit(X_train, y_train)
        pred = busqueda.predict(X_test)
        resultados[nombre] = {**evaluar(y_test, pred), "mejor_C": busqueda.best_params_,
            "f1_macro_validacion_cruzada": float(busqueda.best_score_),
            "reporte_clasificacion": classification_report(y_test, pred, zero_division=0)}
        entrenados[nombre] = busqueda.best_estimator_
    ganador = max(resultados, key=lambda nombre: resultados[nombre]["f1_macro"])
    resumen = {"proyecto": "Codigos postales: provincias Norte/Sur (datos simulados)",
        "registros": len(df), "semilla": SEED, "clases": ["Norte", "Sur"],
        "caracteristicas": list(X.columns), "ganador_test": ganador, "modelos": resultados}
    (OUT / "metricas.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    dibujar_frontera(entrenados["SVM lineal"], X, y)
    print(f"Dataset guardado: {OUT / 'datos_simulados.csv'} ({len(df)} registros)")
    print(f"Modelo con mejor F1 macro en prueba: {ganador}")
    for nombre, m in resultados.items():
        print(f"{nombre}: accuracy={m['accuracy']:.3f}, precision macro={m['precision_macro']:.3f}, recall macro={m['recall_macro']:.3f}, F1 macro={m['f1_macro']:.3f}")
        print("Matriz de confusion (filas=real Norte/Sur; columnas=predicho Norte/Sur):")
        print(np.array(m["matriz_confusion"]))
    informe = ["# Informe: códigos postales Norte/Sur", "",
        "## Objetivo", "Clasificar registros postales simulados como Norte o Sur usando un SVM lineal y comparar el resultado con Regresión Logística.",
        "", "## Datos y método", f"Se generaron {len(df)} registros sintéticos con NumPy. Las variables son el número de zona (100–999) y la distancia simulada al límite regional (km). La etiqueta se genera mediante una regla didáctica con 6% de ruido; no representa el mapa postal real del Ecuador. Se separó 75% para entrenamiento y 25% para prueba, conservando la proporción de clases. GridSearchCV seleccionó C entre 0.1, 1 y 10 mediante validación cruzada estratificada de 5 pliegues, maximizando F1 macro.",
        "", "## Resultados en el conjunto de prueba", "| Modelo | Accuracy | Precisión macro | Recall macro | F1 macro | C elegido |", "|---|---:|---:|---:|---:|---:|"]
    for nombre, m in resultados.items():
        c = next(iter(m["mejor_C"].values()))
        informe.append(f"| {nombre} | {m['accuracy']:.3f} | {m['precision_macro']:.3f} | {m['recall_macro']:.3f} | {m['f1_macro']:.3f} | {c} |")
    informe.append("")
    for nombre, m in resultados.items():
        informe.extend([f"### Matriz de confusión: {nombre}", "Filas = clase real (Norte, Sur); columnas = predicción (Norte, Sur).", "", "```text", str(np.array(m["matriz_confusion"])), "```", ""])
    informe.extend(["## Frontera de decisión", "La imagen `frontera_decision.png` muestra la región que el SVM lineal asigna a cada clase según el número de zona y la distancia al límite. Los puntos son los registros de prueba; la franja de ruido explica parte de los errores.", "", "![Frontera de decisión del SVM lineal](frontera_decision.png)", "", "## Demostración y conclusión", "El programa permite ingresar una zona y una distancia para recibir la clasificación Norte/Sur y una recomendación operativa de revisión. Los modelos aprenden una separación útil para los datos simulados; la evaluación no debe interpretarse como precisión postal real. Para uso real habría que reemplazar el generador por registros geográficos verificados."])
    (OUT / "informe.md").write_text("\n".join(informe) + "\n", encoding="utf-8")
    return entrenados[ganador]


def dibujar_frontera(modelo, X, y):
    x0, x1 = X["zona_postal"].min() - 15, X["zona_postal"].max() + 15
    y0, y1 = 0, 620
    xx, yy = np.meshgrid(np.linspace(x0, x1, 240), np.linspace(y0, y1, 200))
    malla = pd.DataFrame({"zona_postal": xx.ravel(), "distancia_limite_km": yy.ravel()})
    zz = (modelo.predict(malla) == "Norte").reshape(xx.shape).astype(int)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=["#f7c9c9", "#c8e6d0"], alpha=0.72)
    ax.contour(xx, yy, zz, levels=[0.5], colors=["#17324d"], linewidths=2)
    for clase, color, marcador in [("Norte", "#167d4a", "o"), ("Sur", "#bb3e3e", "x")]:
        mask = y == clase
        ax.scatter(X.loc[mask, "zona_postal"], X.loc[mask, "distancia_limite_km"],
                   c=color, marker=marcador, s=17, alpha=0.65, label=f"Real: {clase}")
    ax.set(title="Frontera de decisión - SVM lineal (datos simulados)",
           xlabel="Número de zona postal (3 dígitos)", ylabel="Distancia simulada al límite (km)")
    ax.legend(); ax.grid(alpha=0.18); fig.tight_layout()
    fig.savefig(OUT / "frontera_decision.png", dpi=180); plt.close(fig)


def simular(modelo):
    print("\nSIMULACIÓN DE CLASIFICACIÓN POSTAL (datos demostrativos)")
    while True:
        try:
            zona = input("Número de zona (100-999), o 'salir': ").strip()
            if zona.lower() in {"salir", "s"}: break
            zona = int(zona)
            distancia = float(input("Distancia estimada al límite (km, 0-620): "))
            if not 100 <= zona <= 999 or not 0 <= distancia <= 620:
                print("Dato fuera del rango esperado. Intenta de nuevo.\n"); continue
            registro = pd.DataFrame({"zona_postal": [zona], "distancia_limite_km": [distancia]})
            clase = modelo.predict(registro)[0]
            print(f"Clasificación sugerida: {clase}.")
            print("Acción: verificar provincia y código en una fuente geográfica oficial antes de registrar el envío.\n")
        except ValueError:
            print("Ingresa números válidos.\n")


if __name__ == "__main__":
    modelo = ejecutar()
    simular(modelo)


