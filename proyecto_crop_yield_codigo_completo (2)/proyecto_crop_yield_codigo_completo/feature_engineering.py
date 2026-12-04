"""Transformador compatible con la interfaz Scikit-Learn."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class AgriculturalFeatureAdder(BaseEstimator, TransformerMixin):
    """Añade interacción lluvia-temperatura e intensidad relativa de pesticidas.

    Entrada: columnas numéricas en orden [Year, rainfall, pesticides, avg_temp].
    Fórmulas: lluvia_x_temperatura = lluvia * temperatura;
              pesticidas_por_lluvia = pesticidas / (abs(lluvia) + 1).
    Son atributos experimentales; no implican causalidad o validez agronómica.
    """
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        if self.n_features_in_ != 4:
            raise ValueError('Se esperaban 4 variables numéricas en orden fijo.')
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != 4:
            raise ValueError('Matriz numérica inválida para AgriculturalFeatureAdder.')
        rain = values[:, 1]
        pesticide = values[:, 2]
        temperature = values[:, 3]
        interaction = rain * temperature
        intensity = pesticide / (np.abs(rain) + 1.0)
        return np.column_stack([values, interaction, intensity])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
        return np.asarray(list(input_features) + ['lluvia_x_temperatura', 'pesticidas_por_lluvia'], dtype=object)
