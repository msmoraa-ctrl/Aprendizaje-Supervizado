"""Ingesta reproducible del dataset Crop Yield Prediction (Kaggle)."""
from pathlib import Path
import subprocess
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / 'archive' / 'yield_df.csv'
KAGGLE_DATASET = 'patelris/crop-yield-prediction-dataset'
TARGET = 'hg/ha_yield'
FEATURES = ['Area', 'Item', 'Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
NUMERIC_FEATURES = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
CATEGORICAL_FEATURES = ['Area', 'Item']


def download_dataset(destination: Path | None = None) -> None:
    """Descarga el ZIP de Kaggle usando su CLI configurada y lo descomprime.

    Requiere instalar `kaggle` y configurar credenciales de Kaggle.
    No se realiza una descarga implícita para evitar sustituir archivos sin aviso.
    """
    destination = Path(destination or DEFAULT_CSV.parent)
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, '-m', 'kaggle', 'datasets', 'download',
        '-d', KAGGLE_DATASET, '-p', str(destination), '--unzip'
    ], check=True)


def load_crop_data(csv_path: str | Path | None = None, download_if_missing: bool = False) -> pd.DataFrame:
    """Lee y valida esquema básico sin aprender transformaciones del conjunto completo."""
    csv_path = Path(csv_path) if csv_path is not None else DEFAULT_CSV
    if not csv_path.is_file() and download_if_missing and csv_path == DEFAULT_CSV:
        download_dataset()
    if not csv_path.is_file():
        raise FileNotFoundError(
            f'No se encontró {csv_path}. Coloca yield_df.csv en archive/ '
            'o usa --download (requiere credenciales y CLI de Kaggle).'
        )
    data = pd.read_csv(csv_path)
    data.columns = data.columns.str.strip()
    data = data.loc[:, ~data.columns.str.match(r'^Unnamed:')].copy()
    missing = sorted(set(FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f'Columnas obligatorias ausentes: {missing}. Disponibles: {data.columns.tolist()}')
    # Conversiones deterministas; NO se imputan nulos ni se escalan columnas aquí.
    for name in NUMERIC_FEATURES + [TARGET]:
        data[name] = pd.to_numeric(data[name], errors='coerce')
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)
    if data.empty:
        raise ValueError('El CSV no contiene objetivos numéricos válidos.')
    return data[FEATURES + [TARGET]].copy()
