"""Prueba con datos fabricados; NO evalúa el CSV de Kaggle."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from data_loader import FEATURES, TARGET
from train_model import split_data, train_and_evaluate


def test_synthetic_end_to_end(tmp_path):
    rng = np.random.default_rng(42)
    n = 35
    data = pd.DataFrame({
        'Area': rng.choice(['Ecuador', 'Peru'], n),
        'Item': rng.choice(['Maize', 'Rice'], n),
        'Year': rng.integers(2000, 2018, n),
        'average_rain_fall_mm_per_year': rng.normal(900, 200, n),
        'pesticides_tonnes': rng.uniform(10, 250, n),
        'avg_temp': rng.normal(23, 3, n),
        TARGET: rng.uniform(5000, 32000, n),
    })
    assert all(x in data for x in FEATURES)
    train, test = split_data(data)
    results = train_and_evaluate(train, test, tmp_path)
    assert np.isfinite(results['RMSE_test'])
    assert (tmp_path / 'modelo_pipeline.joblib').exists()
