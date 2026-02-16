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


EXCEL_PATH = "DatosSucios_RLS_Alumnos.xlsx"
SHEET_NAME = "Hoja1"

HEADER_ROW_INDEX = 2

COL_ID = "ID"
COL_X = "Peso_Vehiculo (kg)"
COL_Y = "Rendimiento_KmL"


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


def pedir_numero_positivo(prompt: str):
    while True:
        s = input(prompt).strip()
        try:
            v = float(s)
            if v <= 0:
                warn("Debe ser un numero positivo.")
                continue
            return v
        except ValueError:
            warn("Entrada invalida. Escribe un numero (ej: 1350).")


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

    step("Convirtiendo a numerico (errores -> NaN)")
    before_na_x = df2[COL_X].isna().sum()
    before_na_y = df2[COL_Y].isna().sum()

    df2[COL_X] = pd.to_numeric(df2[COL_X], errors="coerce")
    df2[COL_Y] = pd.to_numeric(df2[COL_Y], errors="coerce")

    after_na_x = df2[COL_X].isna().sum()
    after_na_y = df2[COL_Y].isna().sum()

    not_converted_x = after_na_x - before_na_x
    not_converted_y = after_na_y - before_na_y
    converted_x = len(df2) - after_na_x
    converted_y = len(df2) - after_na_y

    print("Conversion a numero:")
    print(f"{COL_X}: convertidas = {converted_x}, no convertidas = {not_converted_x}")
    print(f"{COL_Y}: convertidas = {converted_y}, no convertidas = {not_converted_y}")

    step("Eliminando duplicados...")
    dup_count = df2.duplicated().sum()
    before = len(df2)
    df2 = df2.drop_duplicates()
    removed_dup = before - len(df2)
    print(f"Duplicados detectados: {dup_count}")
    print(f"Filas eliminadas por duplicados: {removed_dup}")

    step("Manejo de faltantes (dropna en X e Y)...")
    na_counts = df2[[COL_X, COL_Y]].isna().sum()
    print("NaN por columna:")
    print(na_counts)
    before = len(df2)
    df2 = df2.dropna(subset=[COL_X, COL_Y])
    removed_na = before - len(df2)
    print(f"Filas eliminadas por faltantes: {removed_na}")

    step("Outliers con IQR en X (Peso)...")
    q1x, q3x, iqr_x, li_x, ls_x = iqr_limits(df2[COL_X])
    print(f"Q1={q1x:.6f}  Q3={q3x:.6f}  IQR={iqr_x:.6f}")
    print(f"Li={li_x:.6f}  Ls={ls_x:.6f}")
    mask_x = (df2[COL_X] < li_x) | (df2[COL_X] > ls_x)
    out_x = int(mask_x.sum())
    print(f"Outliers identificados en X: {out_x}")
    before = len(df2)
    df2 = df2[~mask_x]
    removed_out_x = before - len(df2)
    print(f"Outliers removidos en X: {removed_out_x}")

    step("Outliers con IQR en Y (Rendimiento)...")
    q1y, q3y, iqr_y, li_y, ls_y = iqr_limits(df2[COL_Y])
    print(f"Q1={q1y:.6f}  Q3={q3y:.6f}  IQR={iqr_y:.6f}")
    print(f"Li={li_y:.6f}  Ls={ls_y:.6f}")
    mask_y = (df2[COL_Y] < li_y) | (df2[COL_Y] > ls_y)
    out_y = int(mask_y.sum())
    print(f"Outliers identificados en Y: {out_y}")
    before = len(df2)
    df2 = df2[~mask_y]
    removed_out_y = before - len(df2)
    print(f"Outliers removidos en Y: {removed_out_y}")

    line("RESUMEN PREPROCESADO")
    total_removed = (len(df) - len(df2))
    print(f"Filas originales: {len(df)}")
    print(f"Filas finales:    {len(df2)}")
    print(f"Total filas eliminadas: {total_removed}")

    return df2


def entrenar_y_evaluar(df2: pd.DataFrame):
    line("ENTRENAMIENTO - REGRESION LINEAL SIMPLE")

    X = df2[[COL_X]].values
    y = df2[COL_Y].values

    model = LinearRegression()
    step("Entrenando modelo...")
    model.fit(X, y)
    ok("Modelo entrenado.")

    y_pred = model.predict(X)

    m = float(model.coef_[0])
    b = float(model.intercept_)
    print(f"Ecuacion: y = {m:.6f}x + {b:.6f}")

    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    print(f"R^2 = {r2:.6f}")
    print(f"MSE = {mse:.6f}")

    return model, X, y, y_pred, m, b


def graficas(df_raw: pd.DataFrame, df_clean: pd.DataFrame, X, y, y_pred):
    line("GRAFICAS")

    step("Grafica ANTES del preprocesado")
    x0 = pd.to_numeric(df_raw[COL_X], errors="coerce")
    y0 = pd.to_numeric(df_raw[COL_Y], errors="coerce")

    plt.figure(figsize=(8, 5))
    plt.scatter(x0, y0, label="Datos sucios")
    plt.title("ANTES: Peso vs Rendimiento")
    plt.xlabel("Peso del Vehiculo (kg)")
    plt.ylabel("Rendimiento (Km/L)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    step("Grafica DESPUES del preprocesado (con linea)")
    order = np.argsort(X.flatten())
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, label="Datos limpios")
    plt.plot(X.flatten()[order], y_pred[order], label="Linea de regresion")
    plt.title("DESPUES: Peso vs Rendimiento (RLS)")
    plt.xlabel("Peso del Vehiculo (kg)")
    plt.ylabel("Rendimiento (Km/L)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    line("PROYECTO 1 - RLS: PESO DEL VEHICULO -> RENDIMIENTO (KM/L)")
    print(f"Excel: {EXCEL_PATH}  Hoja: {SHEET_NAME}")

    df_raw = leer_excel()
    mostrar_info(df_raw, "DATAFRAME ANTES DEL PREPROCESADO (DATOS SUCIOS)")

    df_clean = preprocesar(df_raw)
    mostrar_info(df_clean, "DATAFRAME DESPUES DEL PREPROCESADO (DATOS LIMPIOS)")

    model, X, y, y_pred, m, b = entrenar_y_evaluar(df_clean)

    line("PREDICCION CON ENTRADA DEL USUARIO")
    peso = pedir_numero_positivo("Ingresa el peso del vehiculo en kg: ")
    pred = float(model.predict(np.array([[peso]], dtype=float))[0])
    print(f"Peso ingresado: {peso:.2f} kg")
    print(f"Rendimiento estimado: {pred:.4f} Km/L")
    print(f"Ecuacion: y = {m:.6f}x + {b:.6f}")

    graficas(df_raw, df_clean, X, y, y_pred)

    ok("FIN")


if __name__ == "__main__":
    main()