"""Modelado supervisado: clasificación por niveles y regresión numérica."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, SGDRegressor
from sklearn.metrics import (accuracy_score, ConfusionMatrixDisplay,
                             mean_absolute_error, mean_squared_error)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR

from data_loader import FEATURES, TARGET
from preprocessing import build_preprocessor

RANDOM_STATE = 42
CLASS_NAMES = ['Bajo', 'Medio', 'Alto']


def split_data(data: pd.DataFrame, test_size: float = 0.2):
    """Reserva test antes de ajustar transformaciones o elegir modelos."""
    y = data[TARGET]
    strata = None
    try:
        bins = pd.qcut(y, q=5, labels=False, duplicates='drop')
        if bins.nunique() >= 2 and bins.value_counts().min() >= 2:
            strata = bins
    except ValueError:
        pass
    train, test = train_test_split(data, test_size=test_size,
                                   random_state=RANDOM_STATE, stratify=strata)
    print('Muestreo:', 'estratificado por quintiles de rendimiento' if strata is not None else 'aleatorio reproducible')
    return train.copy(), test.copy()


def _cv_splits(y, classification=False):
    n_splits = min(5, len(y))
    if n_splits < 2:
        raise ValueError('Se requieren al menos dos registros de entrenamiento.')
    if classification and pd.Series(y).value_counts().min() >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def train_regression(train: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> dict:
    """Compara baseline, regresión lineal por gradiente y SVR con CV."""
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    cv = _cv_splits(y_train)
    models = {
        'baseline_mediana': (DummyRegressor(strategy='median'), {}),
        # SGDRegressor minimiza el error cuadrático con descenso de gradiente.
        'regresion_lineal_gradiente': (SGDRegressor(loss='squared_error', max_iter=3000,
            tol=1e-4, random_state=RANDOM_STATE), {'model__alpha': [0.0001, 0.001, 0.01]}),
        'svr': (SVR(), {'model__kernel': ['linear', 'rbf'],
                        'model__C': [0.1, 1, 10], 'model__epsilon': [0.1, 0.5]}),
    }
    comparison, fitted = [], {}
    for name, (estimator, params) in models.items():
        pipe = Pipeline([('preprocess', build_preprocessor()), ('model', estimator)])
        search = GridSearchCV(pipe, params, cv=cv, scoring='neg_root_mean_squared_error',
                              n_jobs=-1, refit=True) if params else None
        if search:
            search.fit(X_train, y_train)
            best = search.best_estimator_
            cv_rmse = -search.best_score_
            best_params = search.best_params_
        else:
            scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                    scoring='neg_root_mean_squared_error', n_jobs=1)
            cv_rmse = float(-scores['test_score'].mean())
            best = pipe.fit(X_train, y_train)
            best_params = {}
        fitted[name] = best
        comparison.append({'modelo': name, 'RMSE_cv': float(cv_rmse),
                           'parametros': json.dumps(best_params, ensure_ascii=False)})
    table = pd.DataFrame(comparison).sort_values('RMSE_cv')
    table.to_csv(output_dir / 'comparacion_regresion_cv.csv', index=False)
    results = []
    for name, model in fitted.items():
        pred = model.predict(X_test)
        results.append({'modelo': name, 'MAE_test': float(mean_absolute_error(y_test, pred)),
                        'RMSE_test': float(np.sqrt(mean_squared_error(y_test, pred)))})
    result_table = pd.DataFrame(results).sort_values('RMSE_test')
    result_table.to_csv(output_dir / 'metricas_regresion_test.csv', index=False)
    selected = str(table.iloc[0]['modelo'])
    joblib.dump(fitted[selected], output_dir / 'modelo_regresion.joblib')
    pd.DataFrame({'real': y_test.to_numpy(), 'prediccion': fitted[selected].predict(X_test)}).to_csv(
        output_dir / 'predicciones_regresion_test.csv', index=False)
    print('\nRegresión: validación cruzada sobre TRAIN\n', table.to_string(index=False))
    print('\nRegresión: métricas TEST\n', result_table.to_string(index=False))
    return {'modelo_seleccionado_cv': selected,
            'metricas_test': result_table.to_dict(orient='records')}


def _class_labels(y, edges):
    return pd.cut(y, bins=edges, labels=CLASS_NAMES, include_lowest=True).astype(str)


def _plot_decision_boundary(fitted_pipeline, X_train, y_train, output: Path):
    """Proyección PCA 2D para visualizar la frontera (ilustrativa, no evaluación)."""
    prep = fitted_pipeline.named_steps['preprocess']
    Z = prep.transform(X_train)
    if hasattr(Z, 'toarray'):
        Z = Z.toarray()
    Z = np.asarray(Z, dtype=float)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pca.fit_transform(Z)
    # La frontera se dibuja en la proyección PCA; el modelo evaluado permanece completo.
    viz = SVC(kernel='rbf', C=1.0, gamma='scale').fit(points, y_train)
    pad = 0.6
    x0, x1 = points[:, 0].min() - pad, points[:, 0].max() + pad
    y0, y1 = points[:, 1].min() - pad, points[:, 1].max() + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, 220), np.linspace(y0, y1, 220))
    region = viz.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.contourf(gx, gy, pd.Categorical(region, categories=CLASS_NAMES).codes,
                alpha=0.22, levels=np.arange(-0.5, len(CLASS_NAMES)+0.5, 1), cmap='viridis')
    for label in CLASS_NAMES:
        mask = np.asarray(y_train) == label
        ax.scatter(points[mask, 0], points[mask, 1], s=16, alpha=0.65, label=label)
    ax.set(title='Frontera SVM en proyección PCA 2D (solo entrenamiento)',
           xlabel='Componente principal 1', ylabel='Componente principal 2')
    ax.legend(title='Nivel de rendimiento')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def train_classification(train: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> dict:
    """Clasifica niveles bajo/medio/alto con Logística y SVC; optimiza en CV."""
    # Los puntos de corte se aprenden solo de train y luego se aplican al test.
    q1, q2 = train[TARGET].quantile([1/3, 2/3]).to_numpy()
    if q1 >= q2:
        raise ValueError('No se pueden formar tres niveles distintos desde el objetivo.')
    edges = [-np.inf, float(q1), float(q2), np.inf]
    y_train = _class_labels(train[TARGET], edges)
    y_test = _class_labels(test[TARGET], edges)
    X_train, X_test = train[FEATURES], test[FEATURES]
    cv = _cv_splits(y_train, classification=True)
    pipe = Pipeline([('preprocess', build_preprocessor()),
                     ('model', LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))])
    params = [
        {'model': [LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)],
         'model__C': [0.1, 1, 10]},
        {'model': [SVC()], 'model__kernel': ['linear', 'poly', 'rbf'],
         'model__C': [0.1, 1, 10]},
    ]
    search = GridSearchCV(pipe, params, cv=cv, scoring='accuracy', n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_test)
    accuracy = float(accuracy_score(y_test, pred))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=CLASS_NAMES,
        display_labels=CLASS_NAMES, cmap='Blues', values_format='d', colorbar=False)
    plt.title('Matriz de confusión — TEST')
    plt.tight_layout()
    plt.savefig(output_dir / 'matriz_confusion_test.png', dpi=160)
    plt.close('all')
    matrix = pd.crosstab(pd.Series(y_test, name='real'), pd.Series(pred, name='predicho'))
    matrix.reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0).to_csv(
        output_dir / 'matriz_confusion_test.csv')
    _plot_decision_boundary(best, X_train, y_train, output_dir / 'frontera_decision_pca.png')
    result = {'modelo': type(best.named_steps['model']).__name__,
              'accuracy_cv': float(search.best_score_), 'accuracy_test': accuracy,
              'mejores_parametros': search.best_params_,
              'cortes_rendimiento_entrenamiento': {'bajo_hasta': float(q1), 'medio_hasta': float(q2)},
              'clases': CLASS_NAMES, 'n_train': len(train), 'n_test': len(test)}
    (output_dir / 'metricas_clasificacion.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame({'real': y_test, 'prediccion': pred}).to_csv(
        output_dir / 'predicciones_clasificacion_test.csv', index=False)
    joblib.dump(best, output_dir / 'modelo_clasificacion.joblib')
    print('\nClasificación: mejor modelo y parámetros por CV:', search.best_params_)
    print(f'Accuracy CV={search.best_score_:.4f}; Accuracy TEST={accuracy:.4f}')
    print('Matriz de confusión TEST:\n', matrix.reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0))
    return result


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame,
                       output_dir: str | Path = 'outputs') -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {'clasificacion': train_classification(train, test, output_dir),
            'regresion': train_regression(train, test, output_dir)}
