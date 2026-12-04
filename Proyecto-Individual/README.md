# Proyecto individual: códigos postales Norte/Sur

Mini-proyecto 4 de la actividad. Usa clasificación supervisada para asignar registros **simulados** a Norte o Sur mediante el número de zona postal y una distancia estimada al límite regional.

## Abrir y ejecutar en VS Code

1. En VS Code, elige **Archivo > Abrir carpeta** y selecciona esta carpeta.
2. Abre una terminal en VS Code.
3. Ejecuta `py -m venv .venv`.
4. En Windows PowerShell activa el entorno con `.\.venv\Scripts\Activate.ps1` (si Windows bloquea la activación, ejecuta directamente `.venv\Scripts\python.exe -m pip install -r requirements.txt` y luego `.venv\Scripts\python.exe main.py`).
5. Instala dependencias: `python -m pip install -r requirements.txt`.
6. Ejecuta `python main.py`. También puedes iniciar `iniciar.bat` con doble clic.

Al inicio se generan los resultados y luego aparece una demostración interactiva. Escribe una zona entre 100 y 999 y una distancia de 0 a 620 km; escribe `salir` para terminar.

## Archivos

- `main.py`: pipeline, comparación de modelos, gráfica e interacción.
- `requirements.txt`: bibliotecas necesarias.
- `iniciar.bat`: crea un entorno, instala las bibliotecas y ejecuta el programa.
- `resultados/datos_simulados.csv`: 800 filas generadas con NumPy.
- `resultados/metricas.json`: métricas y matrices de confusión.
- `resultados/informe.md`: informe listo para revisar o convertir a PDF.
- `resultados/frontera_decision.png`: visualización solicitada.

## Cómo explicarlo

El programa crea ejemplos ficticios, reserva una parte para comprobar el aprendizaje y compara Regresión Logística con SVM lineal. Ambos modelos estandarizan las variables. Una búsqueda con validación cruzada elige el parámetro C. Después se comparan accuracy, precisión, recall y F1 macro; la gráfica muestra qué clase asigna el SVM en cada combinación de zona y distancia. Por último se puede consultar una clasificación nueva y el programa recomienda verificarla con una fuente oficial.

**Importante:** los registros y la regla Norte/Sur son didácticos, no datos postales oficiales. Reemplaza el generador por datos verificados si el caso va a usarse fuera de la clase.
