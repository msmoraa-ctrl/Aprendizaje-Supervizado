"""Punto de entrada para las seis fases de la actividad."""
import argparse
from pathlib import Path
from data_loader import DEFAULT_CSV, download_dataset, load_crop_data
from data_analysis import analyze_crop_data
from train_model import split_data, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Pipeline End-to-End: rendimiento agrícola')
    parser.add_argument('--csv', type=Path, default=DEFAULT_CSV)
    parser.add_argument('--download', action='store_true', help='Descargar CSV usando Kaggle CLI')
    args = parser.parse_args()
    if args.download:
        download_dataset()
    data = load_crop_data(args.csv)
    print(f'Dataset: {len(data)} registros, {len(data.columns)} columnas')
    train, test = split_data(data)
    # Se reserva test ANTES de analizar distribuciones y entrenar transformadores.
    analyze_crop_data(train, BASE_DIR / 'outputs' / 'eda')
    results = train_and_evaluate(train, test, BASE_DIR / 'outputs')
    import json
    (BASE_DIR / 'outputs' / 'resumen_resultados.json').write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nProyecto completado. Resultados en outputs/.')


if __name__ == '__main__':
    main()
