# Documento teórico y metodológico
## Análisis matemático como base de las medidas de riesgo financiero

**Autor:** Diego Pérez Quintero · UMSNH · Licenciatura en Actuaría y Ciencia de Datos

---

## 1. ¿Por qué? (problemática y contexto)

En un curso de Análisis Matemático se demuestran resultados como "la composición de biyecciones es biyección" o "un conjunto acotado tiene ínfimo y supremo". Para un estudiante orientado a riesgos financieros (mercado, crédito, inversión) surge una pregunta legítima: *¿para qué sirve esto en el trabajo?*

La respuesta de este proyecto es doble:

1. **Es el lenguaje en el que están definidas las medidas de riesgo.** El VaR es un ínfimo, el máximo drawdown es un supremo, la diversificación es la desigualdad del triángulo, la existencia del portafolio de mínima varianza es una consecuencia de la compacidad.
2. **Enseña a verificar las condiciones de validez de un modelo.** Un modelo usado fuera de sus supuestos puede ocultar pérdidas grandes. El análisis entrena el hábito de definir con precisión y justificar cada paso; por ejemplo, distinguir "acotado" de "tiene máximo" cambia resultados.

## 2. ¿Para qué? (objetivos e impacto)

**Objetivo general.** Mostrar, con implementaciones verificables, que los conceptos del curso aparecen explícitamente en herramientas de riesgo financiero.

**Objetivos específicos.**
- Implementar VaR, Expected Shortfall y máximo drawdown a partir de sus definiciones matemáticas (ínfimo y supremo).
- Verificar numéricamente la subaditividad de la desviación estándar y la no subaditividad del VaR.
- Comparar las métricas MAE y RMSE y explicar qué decisión implica elegir una u otra.
- Comprobar la convergencia de una serie geométrica (perpetuidad) y de una estimación Monte Carlo.
- Encontrar el portafolio de mínima varianza y justificar su existencia por compacidad.

**Impacto.** Un perfil que no solo "usa fórmulas" sino que sabe de dónde salen, cuándo fallan y cómo comprobarlas en código; esto es relevante para puestos de análisis de riesgos, validación de modelos y ciencia de datos financiera.

## 3. ¿Cómo? (fundamento teórico y metodología)

### 3.1 Supremo, ínfimo y medidas de riesgo

Sea *L* la pérdida de un portafolio con función de distribución *F*. El **Valor en Riesgo** al nivel α es

> VaR_α(L) = ínf { x ∈ ℝ : F(x) ≥ α }.

El conjunto { x : F(x) ≥ α } es no vacío y acotado inferiormente (por la propiedad de completitud de ℝ existe su ínfimo) y, por la continuidad por la derecha de *F*, el ínfimo pertenece al conjunto. Con *n* pérdidas ordenadas L₍₁₎ ≤ … ≤ L₍ₙ₎ la distribución empírica cumple F_n(L₍ₖ₎) = k/n, por lo que

> VaR_α = L₍ₖ₎ con k = ⌈α·n⌉.

Para n = 1,000 y α = 0.99 resulta k = 990. El código lo implementa literalmente (`var_infimo`) y lo comprueba con `assert`.

El **Expected Shortfall** se aproxima como la media de las pérdidas mayores o iguales al VaR. El **máximo drawdown** con valor acumulado V_t es

> MDD = sup_t ( máx_{s≤t} V_s − V_t ) / máx_{s≤t} V_s.

### 3.2 Desigualdades y diversificación

La desviación estándar es una seminorma en L² sobre variables centradas, de modo que cumple la desigualdad del triángulo (desigualdad de Minkowski):

> σ(X + Y) ≤ σ(X) + σ(Y).

Con pesos w₁ = w₂ = ½, σ₁ = σ₂ = 10 % y correlación ρ = 0.5:

> σ_p² = ¼(0.01) + ¼(0.01) + 2·¼·0.5·(0.01) = 0.0075 → σ_p ≈ 8.66 %.

La diferencia respecto al 10 % es el beneficio de diversificar; solo hay igualdad si ρ = 1.

**VaR vs. ES.** La subaditividad, ρ(X+Y) ≤ ρ(X)+ρ(Y), es una de las propiedades de las medidas coherentes de riesgo. El VaR no siempre la cumple. Contraejemplo implementado: dos créditos independientes, cada uno pierde 100 con probabilidad 0.04 y 0 en otro caso. Para α = 0.95, VaR(L₁) = VaR(L₂) = 0 porque P(L ≤ 0) = 0.96 ≥ 0.95, pero P(L₁+L₂ = 0) = 0.9216 < 0.95, así que VaR(L₁+L₂) = 100 > 0. El ES95 individual es 80 y el de la suma 103.2 ≤ 160, es decir, el ES sí es subaditivo. Esta es la razón por la que la regulación bancaria (Basilea) migró hacia el ES.

### 3.3 Métricas y funciones de pérdida

La métrica euclidiana (d₂) conduce a mínimos cuadrados y al RMSE; la del taxista (d₁) conduce al error absoluto medio (MAE). Para errores (1, 1, 1, 10): MAE = 13/4 = 3.25 y RMSE = √(103/4) ≈ 5.07. El RMSE penaliza más el error grande: elegir la métrica equivale a decidir cuánto importan los eventos extremos.

### 3.4 Compacidad y portafolio de mínima varianza

Con *k* activos y la restricción *long-only*, el conjunto de portafolios es el símplex Δ = { w ∈ ℝᵏ : wᵢ ≥ 0, Σwᵢ = 1 }, que es cerrado y acotado, por lo tanto **compacto** (Heine–Borel). La varianza w′Σw es una función continua; por el **teorema de Weierstrass** alcanza su mínimo en Δ. Se resuelve con SLSQP y se verifica por fuerza bruta (50,000 portafolios aleatorios de Dirichlet no mejoran el óptimo).

Aclaración importante: sin la restricción de no negatividad, el conjunto ya no es acotado y la existencia debe argumentarse de otra forma (por ejemplo, con Σ definida positiva, la función es coerciva).

### 3.5 Series, completitud y Monte Carlo

El valor presente de una perpetuidad con pagos unitarios al final de cada periodo es Σₖ vᵏ con v = 1/(1+i). Es una serie geométrica de razón v < 1, así que converge y su suma es v/(1−v) = 1/i. Con i = 5 %, S₂₀₀ = 19.9988 → 20.

La completitud de ℝ (toda sucesión de Cauchy converge) es la base de que los límites de sucesiones de estimaciones existan en ℝ. La convergencia de una estimación Monte Carlo al valor verdadero se garantiza con la **Ley de los Grandes Números** (resultado de probabilidad que usa estas herramientas), no solo por completitud. Se ilustra estimando el VaR 99 % de una normal estándar (valor exacto 2.3263): con 10⁶ escenarios el error absoluto es ≈ 0.003.

### 3.6 Metodología (pasos)

1. Simular 739 días hábiles × 8 activos con semilla fija (factor de mercado + choque idiosincrático, t de Student para colas pesadas).
2. Construir el portafolio igualponderado y su serie de pérdidas.
3. Para cada concepto: definir formalmente, implementar, verificar con `assert` contra el resultado teórico y registrar la métrica.
4. Exportar métricas (`resultados/metricas.csv`) y figuras (`figuras/`).

## 4. Resultados principales

Ver `resultados/metricas.csv`. Ejemplos con los datos incluidos: VaR 99 % diario del portafolio ≈ 2.44 %, ES 99 % ≈ 3.17 %, máximo drawdown ≈ 17.1 %, curtosis en exceso ≈ 2.2 (colas más pesadas que la normal), volatilidad mínima long-only ≈ 10.4 % anual frente a ≈ 13.9 % del portafolio igualponderado.

## 5. Limitaciones

- Datos simulados; no se calibran con series reales.
- VaR y ES históricos asumen que el pasado representa el futuro y dependen del tamaño de muestra.
- El análisis de compacidad se hace bajo restricciones long-only.

## 6. Referencias

- Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent measures of risk. *Mathematical Finance, 9*(3), 203–228.
- Acerbi, C., & Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking & Finance, 26*(7), 1487–1503.
- Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91.
- McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management* (ed. rev.). Princeton University Press.
- Rudin, W. (1976). *Principles of Mathematical Analysis* (3.ª ed.). McGraw-Hill.
- Kellison, S. G. (2009). *The Theory of Interest* (3.ª ed.). McGraw-Hill.
