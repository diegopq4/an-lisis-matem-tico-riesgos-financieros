"""Genera rendimientos diarios simulados (reproducibles) para 8 activos.

Salida: data/rendimientos_simulados.csv  (fecha, activo, rendimiento_log)

Modelo: un factor común de mercado + choque idiosincrático, ambos con
distribución t de Student (5 g.l.) re-escalada a varianza 1, para tener colas
más pesadas que la normal (como ocurre en datos reales de mercado).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 2408835
RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "data" / "rendimientos_simulados.csv"

# activo: (mu anual, sigma anual, carga al factor de mercado)
ACTIVOS = {
    "TEC1": (0.14, 0.28, 0.65),
    "ENE1": (0.11, 0.22, 0.50),
    "FIN1": (0.12, 0.25, 0.55),
    "CON1": (0.09, 0.18, 0.40),
    "TEC2": (0.13, 0.26, 0.60),
    "ENE2": (0.10, 0.20, 0.35),
    "FIN2": (0.15, 0.32, 0.70),
    "CON2": (0.08, 0.15, 0.25),
}
GL = 5  # grados de libertad de la t de Student


def t_estandarizada(rng, n):
    """t de Student con varianza 1 (se divide entre sqrt(gl/(gl-2)))."""
    return rng.standard_t(GL, size=n) / np.sqrt(GL / (GL - 2))


def main():
    rng = np.random.default_rng(SEMILLA)
    fechas = pd.bdate_range("2024-01-02", "2026-10-30")
    n = len(fechas)
    mercado = t_estandarizada(rng, n)
    filas = []
    for activo, (mu, sigma, rho) in ACTIVOS.items():
        z = rho * mercado + np.sqrt(1 - rho**2) * t_estandarizada(rng, n)
        r = mu / 252 + sigma / np.sqrt(252) * z
        filas.append(pd.DataFrame({"fecha": fechas, "activo": activo,
                                   "rendimiento_log": np.round(r, 8)}))
    df = pd.concat(filas, ignore_index=True)
    SALIDA.parent.mkdir(exist_ok=True)
    df.to_csv(SALIDA, index=False)
    print(f"Escrito {SALIDA.relative_to(RAIZ)}: {len(df)} filas, {n} días hábiles x {len(ACTIVOS)} activos")


if __name__ == "__main__":
    main()
