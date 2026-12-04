"""Exploración exclusivamente sobre entrenamiento; sin tocar el test."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from data_loader import TARGET


def analyze_crop_data(train_data: pd.DataFrame, output_dir: str | Path = 'outputs/eda') -> dict:
    """Guarda tablas y gráficos EDA usando únicamente filas de entrenamiento."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_data.head(10).to_csv(output_dir / 'primeras_filas_train.csv', index=False)
    train_data.describe(include='all').to_csv(output_dir / 'estadisticas_train.csv')
    nulls = train_data.isna().sum().sort_values(ascending=False)
    nulls.rename('valores_nulos').to_csv(output_dir / 'nulos_train.csv')
    train_data.dtypes.astype(str).rename('tipo').to_csv(output_dir / 'tipos_train.csv')
    num = train_data.select_dtypes(include='number')
    if not num.empty:
        num.hist(bins=30, figsize=(14, 9))
        plt.suptitle('Histogramas (solo entrenamiento)')
        plt.tight_layout()
        plt.savefig(output_dir / 'histogramas.png', dpi=150)
        plt.close('all')
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=num, orient='h', ax=ax)
        ax.set_title('Valores atípicos: escala original (train)')
        fig.tight_layout()
        fig.savefig(output_dir / 'boxplots.png', dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(num.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
        ax.set_title('Correlaciones numéricas (train)')
        fig.tight_layout()
        fig.savefig(output_dir / 'correlaciones.png', dpi=150)
        plt.close(fig)
        for field in ['average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'Year']:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.scatterplot(data=train_data, x=field, y=TARGET, alpha=0.25, ax=ax)
            ax.set_title(f'{field} vs. {TARGET} (train)')
            fig.tight_layout()
            fig.savefig(output_dir / f'dispersion_{field}.png', dpi=150)
            plt.close(fig)
    for field in ['Area', 'Item']:
        fig, ax = plt.subplots(figsize=(9, 4))
        train_data[field].value_counts().head(15).plot.bar(ax=ax)
        ax.set_title(f'Top 15 de {field} (train)')
        fig.tight_layout()
        fig.savefig(output_dir / f'categorias_{field}.png', dpi=150)
        plt.close(fig)
    print(f'EDA del conjunto TRAIN: {train_data.shape[0]} filas, {train_data.shape[1]} columnas')
    print('\nTipos:\n', train_data.dtypes.to_string())
    print('\nNulos:\n', nulls.to_string())
    print('\nResumen numérico:\n', num.describe().to_string())
    if TARGET in num.columns:
        print('\nAsimetría objetivo (train):', round(float(num[TARGET].skew()), 3))
    print('Gráficos y tablas:', output_dir.resolve())
    return {'nulos': nulls, 'descripcion': train_data.describe(include='all')}
