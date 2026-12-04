"""Pipelines numérico/categórico encapsulados sin data leakage."""
import inspect
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_loader import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from feature_engineering import AgriculturalFeatureAdder


def build_preprocessor() -> ColumnTransformer:
    params = {'handle_unknown': 'ignore'}
    if 'sparse_output' in inspect.signature(OneHotEncoder).parameters:
        params['sparse_output'] = True
    else:
        params['sparse'] = True
    numeric = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('agricultural_features', AgriculturalFeatureAdder()),
        ('scaler', StandardScaler()),
    ])
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(**params)),
    ])
    return ColumnTransformer([
        ('num', numeric, NUMERIC_FEATURES),
        ('cat', categorical, CATEGORICAL_FEATURES),
    ], remainder='drop')
