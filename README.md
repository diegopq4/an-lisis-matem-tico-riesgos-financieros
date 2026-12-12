# Análisis matemático aplicado a riesgos financieros

Proyecto de portafolio · Licenciatura en Actuaría y Ciencia de Datos · Universidad Michoacana de San Nicolás de Hidalgo (UMSNH)
**Autor:** Diego Pérez Quintero

## Resumen ejecutivo

Este repositorio conecta los temas de **Análisis Matemático** (supremo/ínfimo, desigualdades, métricas, compacidad, series, completitud) con herramientas reales de **riesgo financiero** (VaR, Expected Shortfall, máximo drawdown, diversificación, mínimos cuadrados, portafolio de mínima varianza, valor presente de una perpetuidad y convergencia Monte Carlo).

Cada concepto teórico se implementa en Python, se verifica con `assert` y produce métricas y figuras reproducibles. Hallazgos que se pueden comprobar al ejecutar el código:

| Concepto | Resultado verificado |
|---|---|
| VaR como ínfimo | VaR 99 % de 1,000 pérdidas = la pérdida ordenada número 990 |
| Desigualdad del triángulo | 2 activos de 10 % de volatilidad, ρ = 0.5, 50/50 → portafolio de **8.66 %** |
| VaR no es subaditivo | VaR95(L₁+L₂) = 100 > VaR95(L₁)+VaR95(L₂) = 0; el ES sí es subaditivo (103.2 ≤ 160) |
| Métricas | Errores 1, 1, 1, 10 → MAE **3.25**, RMSE **5.07** |
| Series | Perpetuidad con i = 5 %: S₂₀₀ = 19.9988 → 1/i = 20 |
| Compacidad | Portafolio de mínima varianza (long-only) con volatilidad 10.4 % vs 13.9 % del igualponderado |

## Estructura

```
analisis-matematico-riesgos-financieros/
├── README.md
├── requirements.txt
├── docs/documento_teorico.md      # porqué, para qué y cómo (marco teórico y metodología)
├── src/
│   ├── generar_datos.py           # simula los rendimientos (semilla fija)
│   └── analisis.py                # producto principal: análisis completo
├── data/rendimientos_simulados.csv
├── resultados/                    # metricas.csv, pesos_minima_varianza.csv
└── figuras/                       # 4 gráficas .png
```

## Requisitos

- Python 3.10 o superior
- Librerías: `numpy`, `pandas`, `matplotlib`, `scipy` (ver `requirements.txt`)

## Cómo ejecutarlo (paso a paso)

```bash
git clone https://github.com/TU-USUARIO/analisis-matematico-riesgos-financieros.git
cd analisis-matematico-riesgos-financieros

python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

# (opcional) regenerar los datos; el CSV ya viene incluido y el resultado es idéntico
python src/generar_datos.py

python src/analisis.py
```

Salida esperada: 23 métricas impresas en consola, guardadas en `resultados/metricas.csv`, y 4 figuras en `figuras/`. Todas las rutas son relativas a la raíz del repositorio, así que se puede ejecutar desde cualquier carpeta.

## Datos

`data/rendimientos_simulados.csv` contiene 5,912 filas (739 días hábiles × 8 activos, del 2 de enero de 2024 al 30 de octubre de 2026) con columnas `fecha`, `activo`, `rendimiento_log`. Son **datos simulados** (semilla `2408835`) con un factor común de mercado y colas pesadas (t de Student, 5 g. l.). El script `generar_datos.py` los reproduce exactamente.

## Documento teórico

Ver [`docs/documento_teorico.md`](docs/documento_teorico.md): justificación (porqué), objetivo e impacto (para qué) y fundamento matemático con metodología (cómo).

## Limitaciones

- Datos simulados con fines académicos; no constituyen asesoría financiera.
- El conjunto de portafolios es compacto solo bajo la restricción *long-only* (sin ventas en corto); sin ella el mínimo puede no existir o requerir otras condiciones.
