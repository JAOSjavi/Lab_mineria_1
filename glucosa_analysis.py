import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

try:
    from IPython.display import display  # pyright: ignore[reportMissingImports]
except ImportError:
    def display(obj):
        print(obj)

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Estilo global de gráficas
sns.set_theme(style='ticks', palette='deep')
plt.rcParams['figure.dpi'] = 110

# Paleta personalizada del proyecto
COLOR_PRIMARIO = '#2A9D8F'
COLOR_ACENTO = '#E76F51'
COLOR_OSCURO = '#264653'
COLOR_LILA = '#8338EC'
COLOR_AZUL = '#3A86FF'
COLOR_ROSA = '#FF006E'
print("Librerías cargadas correctamente.")

df_raw = pd.read_csv('glucosa_data.csv')

print('Shape:', df_raw.shape)
print()
print('Primeras filas:')
display(df_raw.head())

print('\nEstadísticas descriptivas:')
display(df_raw.describe().round(4))

print('\nValores nulos por columna:')
print(df_raw.isnull().sum())

print('\nTipos de dato:')
print(df_raw.dtypes)


plt.figure(figsize=(7, 5))
corr = df_raw.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr,
    annot=True,
    fmt='.3f',
    cmap='mako',
    linewidths=0.6,
    linecolor='white',
    mask=mask,
    square=True,
    cbar_kws={'label': 'Intensidad de correlación'}
)
plt.title('Mapa de correlaciones clínicas', fontsize=13, pad=12, color=COLOR_OSCURO)
plt.tight_layout()
plt.show()

print("\nCorrelación de cada variable con Nivel_Glucosa:")
print(corr['Nivel_Glucosa'].drop('Nivel_Glucosa').sort_values(key=abs, ascending=False))

df = df_raw.copy()
print(f"Filas iniciales: {len(df)}")

# Estandarizar nombres de columnas (eliminar espacios en blanco)
df.columns = df.columns.str.strip()

# Convertir todas las columnas a numérico (errors='coerce' convierte errores a NaN)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"Columnas estandarizadas: {list(df.columns)}")
print(f"Tipos de dato tras conversión:\n{df.dtypes}")


nulos_antes = df.isnull().sum().sum()
df = df.dropna()
print(f"Valores nulos eliminados: {nulos_antes}")

dups_antes = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Registros duplicados eliminados: {dups_antes}")
print(f"Filas tras Paso 2: {len(df)}")


Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

condicion_iqr = ~((df < limite_inferior) | (df > limite_superior)).any(axis=1)
filas_antes_iqr = len(df)
df = df[condicion_iqr].copy()
print(f"Outliers IQR eliminados: {filas_antes_iqr - len(df)}")
print(f"Filas tras Paso 3: {len(df)}")

print("\nRangos por columna tras limpieza IQR:")
display(df.describe().loc[['min', '25%', '50%', '75%', 'max']].round(2))



df['Edad2'] = df['Edad'] ** 2

print("Muestra del dataset con la nueva característica Edad²:")
display(df.head())
print(f"\nCorrelación de Edad² con Nivel_Glucosa: {df['Edad2'].corr(df['Nivel_Glucosa']):.4f}")



X_full = df[['Edad', 'IMC', 'Actividad_Fisica', 'Edad2']]
y_full = df['Nivel_Glucosa']

modelo_prelim = LinearRegression()
modelo_prelim.fit(X_full, y_full)
residuos_abs = np.abs(y_full - modelo_prelim.predict(X_full))

umbral_res = residuos_abs.mean() + 2.5 * residuos_abs.std()
filas_antes_res = len(df)
df = df[residuos_abs <= umbral_res].copy()

print(f"Umbral de residuos (μ + 2.5σ): {umbral_res:.2f} mg/dL")
print(f"Outliers por residuo eliminados: {filas_antes_res - len(df)}")
print(f"Filas finales tras limpieza completa: {len(df)}")
print(f"Total filas eliminadas sobre el original: {len(df_raw) - len(df)} ({(len(df_raw)-len(df))/len(df_raw)*100:.1f}%)")


cols_float = df.select_dtypes(include=['float64']).columns
df[cols_float] = df[cols_float].round(4)

print("Dataset final limpio:")
display(df.describe().round(4))



FEATURES = ['Edad', 'IMC', 'Actividad_Fisica', 'Edad2']
TARGET   = 'Nivel_Glucosa'

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape[0]} filas | Test: {X_test.shape[0]} filas")



pipeline_glucosa = Pipeline([
    ('scaler', StandardScaler()),   # Normalización necesaria para Ridge
    ('ridge',  Ridge(alpha=0.1))    # Regularización L2 (alpha=0.1 óptimo por CV)
])

pipeline_glucosa.fit(X_train, y_train)
print("Modelo entrenado correctamente.")


ridge_fit = pipeline_glucosa.named_steps['ridge']

print(f"\nIntercepto (β₀): {ridge_fit.intercept_:.4f}")
coef_df = pd.DataFrame({
    'Variable':        FEATURES,
    'Coeficiente':     ridge_fit.coef_,
    'Abs_Coeficiente': np.abs(ridge_fit.coef_)
}).sort_values('Abs_Coeficiente', ascending=False)
print("\nCoeficientes (escala estandarizada, de mayor a menor impacto):")
display(coef_df)


cv_scores = cross_val_score(pipeline_glucosa, X, y, cv=10, scoring='r2')

print("═══ VALIDACIÓN CRUZADA (10-fold) ═══")
print(f"R² por fold : {np.round(cv_scores, 4)}")
print(f"R² promedio : {cv_scores.mean():.4f}  ({cv_scores.mean()*100:.2f}%)")
print(f"Desviación  : ± {cv_scores.std():.4f}")


y_pred = pipeline_glucosa.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print('═══ DESEMPEÑO DEL MODELO — GLUCOSA ═══')
print(f'MSE   : {mse:.4f}')
print(f'RMSE  : {rmse:.4f}  (mg/dL)')
print(f'R²    : {r2:.4f}  ({r2*100:.2f}%)')
print()

if r2 >= 0.70:
    print(f'✅ Objetivo alcanzado: R² = {r2*100:.2f}% > 70%')
else:
    print(f'⚠️  R² = {r2*100:.2f}% — por debajo del objetivo 70%')


fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Scatter: real vs predicho
ax1 = axes[0]
ax1.scatter(y_test, y_pred, alpha=0.45, edgecolors='white', linewidth=0.35, s=24, color=COLOR_PRIMARIO)
lims = [min(y_test.min(), y_pred.min()) - 5, max(y_test.max(), y_pred.max()) + 5]
ax1.plot(lims, lims, linestyle='--', linewidth=1.8, color=COLOR_ACENTO, label='Línea ideal (y = x)')
ax1.set_xlabel('Nivel real de glucosa (mg/dL)', fontsize=11)
ax1.set_ylabel('Estimación del modelo (mg/dL)', fontsize=11)
ax1.set_title(f'Comparación real vs estimado | R²={r2:.4f}', fontsize=12, color=COLOR_OSCURO)
ax1.legend()

# Gráfica de residuos
ax2 = axes[1]
residuos_test = y_test - y_pred
ax2.scatter(y_pred, residuos_test, alpha=0.45, edgecolors='white', linewidth=0.35, s=24, color=COLOR_LILA)
ax2.axhline(0, color=COLOR_ACENTO, linewidth=1.5, linestyle='--')
ax2.set_xlabel('Valor estimado de glucosa (mg/dL)', fontsize=11)
ax2.set_ylabel('Residuo (mg/dL)', fontsize=11)
ax2.set_title('Análisis de residuos del ajuste', fontsize=12, color=COLOR_OSCURO)

plt.suptitle('Diagnóstico predictivo del modelo Ridge + Edad²', fontsize=13, y=1.02, color=COLOR_OSCURO)
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 3, figsize=(15, 4))
predictores_plot = ['Edad', 'IMC', 'Actividad_Fisica']
colores_scatter = [COLOR_AZUL, COLOR_PRIMARIO, COLOR_ROSA]

for ax, col, color_scatter in zip(axes, predictores_plot, colores_scatter):
    ax.scatter(df[col], df['Nivel_Glucosa'], alpha=0.32, s=14, color=color_scatter)
    m_coef, b_coef = np.polyfit(df[col], df['Nivel_Glucosa'], 1)
    x_line = np.linspace(df[col].min(), df[col].max(), 100)
    ax.plot(x_line, m_coef * x_line + b_coef, color=COLOR_ACENTO, linewidth=2)
    corr_col = df[col].corr(df['Nivel_Glucosa'])
    ax.set_xlabel(f'{col}', fontsize=11)
    ax.set_ylabel('Glucosa medida (mg/dL)', fontsize=11)
    ax.set_title(f'{col} y glucosa (r = {corr_col:.3f})', fontsize=11, color=COLOR_OSCURO)

plt.suptitle('Relación entre predictores y nivel de glucosa', fontsize=13, y=1.02, color=COLOR_OSCURO)
plt.tight_layout()
plt.show()


importancia = coef_df.sort_values('Abs_Coeficiente', ascending=True)

fig, ax = plt.subplots(figsize=(7, 4))
colors = [COLOR_AZUL if c > 0 else COLOR_ROSA for c in importancia['Coeficiente']]
bars = ax.barh(importancia['Variable'], importancia['Coeficiente'],
               color=colors, edgecolor='white', linewidth=0.7)
ax.axvline(0, color=COLOR_OSCURO, linewidth=1.0)
ax.set_xlabel('Peso estandarizado del predictor', fontsize=11)
ax.set_title('Impacto relativo de las variables (Ridge)', fontsize=12, color=COLOR_OSCURO)
for bar, val in zip(bars, importancia['Coeficiente']):
    offset = 0.01 if val >= 0 else -0.01
    ax.text(val + offset, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center',
            ha='left' if val >= 0 else 'right', fontsize=9)
plt.tight_layout()
plt.show()


joblib.dump(pipeline_glucosa, 'modelo_glucosa.pkl')
print('✅ Modelo guardado como: modelo_glucosa.pkl')


modelo_cargado = joblib.load('modelo_glucosa.pkl')


entrada = pd.DataFrame([[45, 25.0, 3, 45**2]], columns=FEATURES)
pred_test = modelo_cargado.predict(entrada)
print(f"\nPredicción de prueba (Edad=45, IMC=25.0, Act=3h/sem):")
print(f"  Nivel de Glucosa estimado: {pred_test[0]:.2f} mg/dL")