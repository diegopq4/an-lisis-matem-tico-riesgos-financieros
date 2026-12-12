"""Análisis matemático aplicado a riesgos financieros.

Cada sección implementa un concepto del curso de Análisis Matemático y lo
conecta con una medida o modelo de riesgo. Ejecutar desde la raíz del repo:

    python src/analisis.py

Entradas : data/rendimientos_simulados.csv  (se genera con src/generar_datos.py)
Salidas  : resultados/metricas.csv, figuras/*.png
"""
from math import ceil, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "rendimientos_simulados.csv"
FIG = RAIZ / "figuras"
RES = RAIZ / "resultados"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

metricas = []  # (sección, métrica, valor)


def reg(seccion, nombre, valor):
    metricas.append((seccion, nombre, float(valor)))
    print(f"  [{seccion}] {nombre}: {valor:.6g}")


# ---------------------------------------------------------------- datos
if not DATOS.exists():
    raise SystemExit("Falta data/rendimientos_simulados.csv; ejecuta primero: python src/generar_datos.py")
rend = (pd.read_csv(DATOS, parse_dates=["fecha"])
        .pivot(index="fecha", columns="activo", values="rendimiento_log"))
w_igual = np.full(rend.shape[1], 1 / rend.shape[1])
r_port = rend.values @ w_igual  # rendimiento log diario del portafolio igualponderado
perdidas = -r_port


# ------------------------------------------------ 1. Supremo e ínfimo
def var_infimo(perd, alfa):
    """VaR_a(L) = inf{x : F_n(x) >= a}, con F_n la distribución empírica.

    Con n pérdidas ordenadas L(1) <= ... <= L(n), F_n(L(k)) = k/n, así que el
    ínfimo se alcanza en el menor k con k/n >= a, es decir k = ceil(a*n).
    """
    ordenadas = np.sort(perd)
    k = ceil(alfa * len(ordenadas))
    return ordenadas[k - 1]


def es(perd, alfa):
    """Expected Shortfall empírico: media de las pérdidas >= VaR."""
    v = var_infimo(perd, alfa)
    return perd[perd >= v].mean()


def max_drawdown(r_log):
    """MDD = sup_t ( max_{s<=t} V_s - V_t ) / max_{s<=t} V_s, con V = valor acumulado."""
    valor = np.exp(np.cumsum(r_log))
    pico = np.maximum.accumulate(valor)
    return ((pico - valor) / pico).max()


print("1. Supremo e ínfimo: VaR, ES y drawdown")
# 1,000 pérdidas simuladas (bootstrap de las históricas), como en el ejemplo del trabajo
sim = np.random.default_rng(11).choice(perdidas, size=1000, replace=True)
reg("1", "VaR99 (ínfimo, k=990) sobre 1000 pérdidas", var_infimo(sim, 0.99))
assert var_infimo(sim, 0.99) == np.sort(sim)[989]  # "la pérdida número 990"
reg("1", "VaR99 portafolio (muestra completa)", var_infimo(perdidas, 0.99))
reg("1", "ES99 portafolio (muestra completa)", es(perdidas, 0.99))
reg("1", "Máximo drawdown portafolio", max_drawdown(r_port))

# ------------------------------------------- 2. Desigualdad del triángulo
print("2. Desigualdades: Minkowski y diversificación")
s1 = s2 = 0.10
rho = 0.5
w = 0.5
var_p = w**2 * s1**2 + w**2 * s2**2 + 2 * w * w * rho * s1 * s2
reg("2", "Volatilidad de 2 activos (10%, rho=0.5, 50/50)", sqrt(var_p))  # 0.0866
assert abs(sqrt(var_p) - 0.0866) < 1e-4
a, b = rend.iloc[:, 0].values, rend.iloc[:, 1].values
lado_izq = np.std(a + b)
lado_der = np.std(a) + np.std(b)
reg("2", "sigma(X+Y) con datos simulados", lado_izq)
reg("2", "sigma(X)+sigma(Y) con datos simulados", lado_der)
assert lado_izq <= lado_der  # subaditividad de la desviación estándar

# VaR NO es subaditivo (contraejemplo clásico) pero ES sí.
# Dos créditos independientes; cada uno pierde 100 con prob. 0.04, si no 0.
p_def = 0.04
var_individual = 0.0  # P(L<=0)=0.96 >= 0.95  -> VaR95 = 0
# L1+L2: 0 con prob 0.96^2=0.9216 (<0.95) -> el primer x con F(x)>=0.95 es 100
prob_cero = (1 - p_def) ** 2
var_suma = 0.0 if prob_cero >= 0.95 else 100.0
reg("2", "VaR95 crédito individual", var_individual)
reg("2", "VaR95 de la suma de 2 créditos", var_suma)
assert var_suma > 2 * var_individual  # viola subaditividad
# ES95 exacta de la suma, con su distribución exacta {0: 0.9216, 100: 0.0768, 200: 0.0016}
valores, probs = np.array([0, 100, 200.0]), np.array([0.9216, 0.0768, 0.0016])
cola = 0.05
acum, es_suma = 0.0, 0.0
for v, p in sorted(zip(valores, probs), reverse=True):
    tomar = min(p, cola - acum)
    es_suma += v * tomar
    acum += tomar
    if acum >= cola:
        break
es_suma /= cola
es_ind = (100 * 0.04 + 0 * 0.01) / 0.05  # cola 5%: 4% de pérdida 100 y 1% de pérdida 0 -> 80
reg("2", "ES95 individual", es_ind)
reg("2", "ES95 de la suma", es_suma)
assert es_suma <= 2 * es_ind + 1e-9  # ES sí es subaditivo

# ------------------------------------------------------------ 3. Métricas
print("3. Métricas: error absoluto vs cuadrático")
err = np.array([1, 1, 1, 10.0])
reg("3", "MAE de [1,1,1,10]", np.abs(err).mean())          # 3.25
reg("3", "RMSE de [1,1,1,10]", np.sqrt((err**2).mean()))   # 5.0744
assert abs(np.abs(err).mean() - 3.25) < 1e-12

# --------------------------------------------- 4. Series y completitud
print("4. Series: perpetuidad")
i = 0.05
n = np.arange(1, 201)
sumas = np.cumsum((1 / (1 + i)) ** n)  # S_n = sum_{k=1}^n v^k
reg("4", "Suma parcial n=200 (i=5%)", sumas[-1])
reg("4", "Límite teórico 1/i", 1 / i)
reg("4", "Error |S_200 - 1/i|", abs(sumas[-1] - 1 / i))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(n, sumas, label="Suma parcial $S_n$")
ax.axhline(1 / i, color="red", ls="--", label="Límite $1/i = 20$")
ax.set(xlabel="n", ylabel="valor presente", title="Perpetuidad: convergencia de la serie geométrica")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "perpetuidad.png", dpi=130)
plt.close(fig)

# ------------------------------- 5. Convergencia de Monte Carlo (LLN)
print("5. Convergencia Monte Carlo del VaR 99% (normal estándar)")
rng = np.random.default_rng(7)
verdadero = norm.ppf(0.99)
tamanos = np.unique(np.logspace(2, 6, 25).astype(int))
estim = [var_infimo(rng.standard_normal(m), 0.99) for m in tamanos]
reg("5", "VaR99 verdadero N(0,1)", verdadero)
reg("5", "VaR99 estimado con 1e6 escenarios", estim[-1])
reg("5", "Error absoluto con 1e6 escenarios", abs(estim[-1] - verdadero))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.semilogx(tamanos, estim, "o-", ms=3, label="Estimación Monte Carlo")
ax.axhline(verdadero, color="red", ls="--", label=f"Valor exacto {verdadero:.4f}")
ax.set(xlabel="escenarios simulados", ylabel="VaR 99%", title="Convergencia del VaR simulado")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "convergencia_montecarlo.png", dpi=130)
plt.close(fig)

# ------------------ 6. Compacidad: portafolio de mínima varianza (Weierstrass)
print("6. Compacidad: portafolio de mínima varianza long-only")
cov = rend.cov().values * 252
k = cov.shape[0]
res = minimize(lambda x: x @ cov @ x, w_igual, method="SLSQP",
               bounds=[(0, 1)] * k,
               constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}])
w_opt = res.x
reg("6", "Volatilidad anual portafolio igualponderado", sqrt(w_igual @ cov @ w_igual))
reg("6", "Volatilidad anual mínima (long-only)", sqrt(w_opt @ cov @ w_opt))
# verificación por fuerza bruta: ningún portafolio aleatorio del símplex mejora al óptimo
pruebas = rng.dirichlet(np.ones(k), size=50000)
vols = np.sqrt(np.einsum("ij,jk,ik->i", pruebas, cov, pruebas))
reg("6", "Mejor volatilidad entre 50,000 portafolios aleatorios", vols.min())
assert sqrt(w_opt @ cov @ w_opt) <= vols.min() + 1e-6
pd.Series(w_opt, index=rend.columns, name="peso").round(4).to_csv(RES / "pesos_minima_varianza.csv")

fig, ax = plt.subplots(figsize=(6, 3.5))
mu = rend.mean().values * 252
ax.scatter(vols, pruebas @ mu, s=2, alpha=0.25, label="Portafolios aleatorios")
ax.scatter(sqrt(w_opt @ cov @ w_opt), w_opt @ mu, color="red", zorder=3, label="Mínima varianza")
ax.set(xlabel="volatilidad anual", ylabel="rendimiento esperado anual", title="Conjunto de portafolios alcanzables")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "frontera_portafolios.png", dpi=130)
plt.close(fig)

# ------------------------------------------------ 7. Colas pesadas
print("7. Cardinalidad/distribución: curtosis en exceso del portafolio")
x = r_port - r_port.mean()
reg("7", "Curtosis en exceso del portafolio", (x**4).mean() / (x**2).mean() ** 2 - 3)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(perdidas, bins=60, alpha=0.8)
ax.axvline(var_infimo(perdidas, 0.99), color="red", ls="--", label="VaR 99%")
ax.axvline(es(perdidas, 0.99), color="black", ls=":", label="ES 99%")
ax.set(xlabel="pérdida diaria (log)", ylabel="frecuencia", title="Distribución de pérdidas del portafolio")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "distribucion_perdidas.png", dpi=130)
plt.close(fig)

pd.DataFrame(metricas, columns=["seccion", "metrica", "valor"]).to_csv(RES / "metricas.csv", index=False)
print(f"\nListo: {len(metricas)} métricas en resultados/metricas.csv y 4 figuras en figuras/")
