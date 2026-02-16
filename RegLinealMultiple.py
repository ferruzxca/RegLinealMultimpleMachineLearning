import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

try:
    from colorama import Fore, Style, init
    init(autoreset=True)
    C1, C2, C3, C0 = Fore.CYAN, Fore.GREEN, Fore.YELLOW, Style.RESET_ALL
except Exception:
    C1 = C2 = C3 = C0 = ""


EXCEL_PATH = "DatosSucios_RLM_Alumno.xlsx"
SHEET_NAME = "Hoja1"

HEADER_ROW_INDEX = 1

COL_ID = "ID"
COL_X1 = "Metros Cuadrados (x1\u200b)"
COL_X2 = "Habitaciones (x2\u200b)"
COL_X3 = "Antigüedad (años) (x3\u200b)"
COL_X4 = "Distancia al Centro (km) (x4\u200b)"
COL_Y  = "Precio (USD) (y)"


def line(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def step(msg):
    print(f"{C1}{msg}{C0}")


def ok(msg):
    print(f"{C2}{msg}{C0}")


def warn(msg):
    print(f"{C3}{msg}{C0}")


def iqr_limits(series: pd.Series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    li = q1 - 1.5 * iqr
    ls = q3 + 1.5 * iqr
    return q1, q3, iqr, li, ls


def pedir_float_positivo(prompt: str):
    while True:
        s = input(prompt).strip()
        try:
            v = float(s)
            if v <= 0:
                warn("Debe ser un numero positivo.")
                continue
            return v
        except ValueError:
            warn("Entrada invalida. Escribe un numero (ej: 120).")


def leer_excel():
    step("Leyendo Excel y detectando header...")
    df_raw = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME, header=HEADER_ROW_INDEX)
    df_raw = df_raw.loc[:, ~df_raw.columns.astype(str).str.contains("^Unnamed")]
    ok("Excel leido.")
    return df_raw


def mostrar_info(df, title):
    line(title)
    print(df)
    print(f"\nFilas: {len(df)}  Columnas: {len(df.columns)}")
    print("\nTipos de datos:")
    print(df.dtypes)


def preprocesar(df: pd.DataFrame):
    line("PREPROCESADO")
    df2 = df.copy()

    cols_num = [COL_X1, COL_X2, COL_X3, COL_X4, COL_Y]

    step("Convirtiendo columnas a numerico (errores -> NaN)")
    conv_report = {}
    for c in cols_num:
        before_na = df2[c].isna().sum()
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
        after_na = df2[c].isna().sum()
        not_conv = after_na - before_na
        conv = len(df2) - after_na
        conv_report[c] = (conv, not_conv)

    print("Conversion a numero (convertidas, no convertidas):")
    for c, (a, b) in conv_report.items():
        print(f"{c}: {a}, {b}")

    step("Eliminando duplicados...")
    dup_count = df2.duplicated().sum()
    before = len(df2)
    df2 = df2.drop_duplicates()
    removed_dup = before - len(df2)
    print(f"Duplicados detectados: {dup_count}")
    print(f"Filas eliminadas por duplicados: {removed_dup}")

    step("Manejo de faltantes (dropna en variables y)...")
    na_counts = df2[cols_num].isna().sum()
    print("NaN por columna:")
    print(na_counts)
    before = len(df2)
    df2 = df2.dropna(subset=cols_num)
    removed_na = before - len(df2)
    print(f"Filas eliminadas por faltantes: {removed_na}")

    line("OUTLIERS (IQR) POR COLUMNA")
    total_out_removed = 0
    for c in cols_num:
        step(f"IQR en: {c}")
        q1, q3, iqr, li, ls = iqr_limits(df2[c])
        print(f"Q1={q1:.6f}  Q3={q3:.6f}  IQR={iqr:.6f}")
        print(f"Li={li:.6f}  Ls={ls:.6f}")
        mask = (df2[c] < li) | (df2[c] > ls)
        out = int(mask.sum())
        print(f"Outliers identificados: {out}")
        before = len(df2)
        df2 = df2[~mask]
        removed = before - len(df2)
        total_out_removed += removed
        print(f"Outliers removidos: {removed}\n")

    line("RESUMEN PREPROCESADO")
    total_removed = len(df) - len(df2)
    print(f"Filas originales: {len(df)}")
    print(f"Filas finales:    {len(df2)}")
    print(f"Total filas eliminadas: {total_removed}")

    return df2


def entrenar_y_evaluar(df2: pd.DataFrame):
    line("ENTRENAMIENTO - REGRESION LINEAL MULTIPLE")

    X = df2[[COL_X1, COL_X2, COL_X3, COL_X4]].values
    y = df2[COL_Y].values

    model = LinearRegression()
    step("Entrenando modelo...")
    model.fit(X, y)
    ok("Modelo entrenado.")

    y_pred = model.predict(X)

    b0 = float(model.intercept_)
    coefs = model.coef_.astype(float)

    print("Ecuacion: y = b0 + b1*x1 + b2*x2 + b3*x3 + b4*x4")
    print(f"b0 = {b0:.6f}")
    print(f"b1 (Metros)       = {coefs[0]:.6f}")
    print(f"b2 (Habitaciones) = {coefs[1]:.6f}")
    print(f"b3 (Antiguedad)   = {coefs[2]:.6f}")
    print(f"b4 (Distancia)    = {coefs[3]:.6f}")

    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    print(f"R^2 = {r2:.6f}")
    print(f"MSE = {mse:.6f}")

    return model, X, y, y_pred, b0, coefs


def scatter_plots(df_raw: pd.DataFrame, df_clean: pd.DataFrame):
    line("GRAFICAS DISPERSION (ANTES Y DESPUES)")
    vars_x = [(COL_X1, "Metros cuadrados"), (COL_X2, "Habitaciones"), (COL_X3, "Antiguedad"), (COL_X4, "Distancia al centro")]

    step("Dispersion ANTES")
    for col, name in vars_x:
        x0 = pd.to_numeric(df_raw[col], errors="coerce")
        y0 = pd.to_numeric(df_raw[COL_Y], errors="coerce")
        plt.figure(figsize=(7, 4.5))
        plt.scatter(x0, y0, label=f"Antes: {name} vs Precio")
        plt.title(f"ANTES: {name} vs Precio")
        plt.xlabel(name)
        plt.ylabel("Precio (USD)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    step("Dispersion DESPUES")
    for col, name in vars_x:
        plt.figure(figsize=(7, 4.5))
        plt.scatter(df_clean[col], df_clean[COL_Y], label=f"Despues: {name} vs Precio")
        plt.title(f"DESPUES: {name} vs Precio")
        plt.xlabel(name)
        plt.ylabel("Precio (USD)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def heatmap_corr(df_clean: pd.DataFrame):
    line("HEATMAP DE CORRELACION")

    cols = [COL_X1, COL_X2, COL_X3, COL_X4, COL_Y]
    corr = df_clean[cols].corr(numeric_only=True)
    print("Matriz de correlacion:")
    print(corr)

    plt.figure(figsize=(7, 6))
    plt.imshow(corr.values, aspect="auto")
    plt.title("Heatmap de correlacion")
    plt.xticks(range(len(cols)), ["x1_m2", "x2_hab", "x3_ant", "x4_dist", "y_precio"], rotation=45, ha="right")
    plt.yticks(range(len(cols)), ["x1_m2", "x2_hab", "x3_ant", "x4_dist", "y_precio"])
    plt.colorbar()
    plt.tight_layout()
    plt.show()


def main():
    line("PROYECTO 1 - RLM: 4 VARIABLES -> PRECIO CASA")
    print(f"Excel: {EXCEL_PATH}  Hoja: {SHEET_NAME}")

    df_raw = leer_excel()
    mostrar_info(df_raw, "DATAFRAME ANTES DEL PREPROCESADO (DATOS SUCIOS)")

    df_clean = preprocesar(df_raw)
    mostrar_info(df_clean, "DATAFRAME DESPUES DEL PREPROCESADO (DATOS LIMPIOS)")

    model, X, y, y_pred, b0, coefs = entrenar_y_evaluar(df_clean)

    line("PREDICCION CON ENTRADAS DEL USUARIO")
    x1 = pedir_float_positivo("1) Metros cuadrados: ")
    x2 = pedir_float_positivo("2) Numero de habitaciones: ")
    x3 = pedir_float_positivo("3) Antiguedad (anios): ")
    x4 = pedir_float_positivo("4) Distancia al centro (km): ")

    pred = float(model.predict(np.array([[x1, x2, x3, x4]], dtype=float))[0])
    print(f"Precio estimado: {pred:.2f} USD")
    print("Ecuacion:")
    print(f"y = {b0:.6f} + ({coefs[0]:.6f})*x1 + ({coefs[1]:.6f})*x2 + ({coefs[2]:.6f})*x3 + ({coefs[3]:.6f})*x4")

    scatter_plots(df_raw, df_clean)
    heatmap_corr(df_clean)

    ok("FIN")


if __name__ == "__main__":
    main()