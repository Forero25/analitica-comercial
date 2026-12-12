# Analítica comercial

Código y resultados de dos ensayos del portafolio de José Nicolás Forero Urrego. Todo con datos públicos.

## 1. Lead scoring que sí usan los vendedores

`src/lead_scoring.py` · resultados en `publicado/lead_scoring.json`

**Pregunta.** Si un equipo solo alcanza a llamar a una parte de sus leads, ¿cuántas ventas más trae empezar por donde dice un modelo?

**Datos.** Bank Marketing (Moro, Cortez y Rita, 2014; UCI Machine Learning Repository, CC BY 4.0): 41.188 llamadas de una campaña de depósitos a plazo, ordenadas por fecha de mayo de 2008 a noviembre de 2010.

**Diseño, fijado antes de mirar la prueba**
- Sin `duration` (se conoce después de la llamada) y sin las variables macroeconómicas ni el mes: son iguales para todos los leads de un mismo mes, así que dicen cuántos compran, no quiénes.
- La lista se arma dentro de cada uno de los 26 meses de campaña, como trabaja un equipo con los leads que tiene hoy.
- División temporal: 9 meses entrenan, 1 calibra y los 16 más recientes son la prueba.
- Referencias: el orden de llegada y una regla de vendedor (primero quien ya compró en una campaña anterior).
- Métrica principal: qué parte de las ventas del mes se captura llamando solo al 20 % de la lista, con intervalo del 95 % por remuestreo.

Además: la curva de captura cada 5 % de capacidad para todas las estrategias y una estrategia híbrida (la regla del vendedor decide primero y el modelo ordena dentro de cada escalón).

**Resultado** (prueba: 16 meses, 4.964 llamadas). Parte de las ventas de cada mes que se captura llamando al 20 % de la lista, con su IC del 95 %:

| Estrategia | Ventas capturadas | Llamadas por venta |
|---|---|---|
| Orden de llegada | 18,1 % (16,9 a 19,5) | 2,48 |
| Regla: primero quien ya compró | 29,7 % (28,3 a 31,1) | 1,51 |
| Regresión logística | 30,2 % (28,8 a 31,4) | 1,49 |
| Gradient boosting | 26,5 % (25,2 a 27,9) | 1,69 |
| Regla y, dentro de cada escalón, el modelo | 30,6 % (29,2 a 31,7) | 1,47 |

La regla del vendedor ya captura casi todo lo que captura el mejor modelo, y la estrategia híbrida apenas la mejora: los intervalos se traslapan. El gradient boosting queda por debajo de la regresión logística. La misma regresión con las variables macroeconómicas y el mes marca un AUC de 0,79 si se evalúa con una división al azar, y de 0,59 si se evalúa hacia adelante: es la trampa que el diseño evita.

Artículo: [ES](https://nicolasforero.pages.dev/escritos/lead-scoring/) · [EN](https://nicolasforero.pages.dev/en/writing/lead-scoring/).

## 2. Un dashboard no es una decisión

`src/tablero_decision.py` · resultados en `publicado/tablero_decision.json`

**Pregunta.** Con el mismo dato (el porcentaje de contratación directa de cada alcaldía), ¿qué cambia entre mostrarlo en un tablero y usarlo para decidir qué 20 alcaldías revisar?

**Datos.** Los agregados del [observatorio de contratación pública](https://github.com/Forero25/observatorio-secop-datos) (SECOP II, CC BY-SA 4.0), que el script descarga.

**Método.** El tablero ordena por porcentaje. La decisión encoge cada porcentaje hacia el de sus pares según cuántos contratos tiene (Bayes empírico, beta-binomial) y prioriza por contratos directos por encima de la mediana. Se compara qué tanto se sostiene cada lista de un año al siguiente.

Son señales estadísticas para orientar una revisión, no acusaciones; el análisis no nombra municipios.

Además: la persistencia de las dos listas en cada par de años, la sensibilidad a listas de 10, 20 y 50 alcaldías, un embudo (porcentaje contra número de contratos, con la banda del 90 % que produciría el azar alrededor de la mediana; puntos anónimos) y un ejemplo de encogimiento con dos alcaldías hipotéticas.

**Resultado** (2025, 558 alcaldías, 219.120 contratos; listas de 20). Las 20 primeras del tablero tienen una mediana de 43 contratos, 9 con menos de 30 y 10 con 100 % de contratación directa; las 20 de la decisión, una mediana de 2.942 y ninguna con menos de 30. De los contratos directos por encima de la mediana, la lista del tablero cubre el 15,0 % y la de la decisión el 57,6 %. De 2024 a 2025 repiten 3 de 20 alcaldías del tablero y 17 de 20 de la decisión. Solo 6 alcaldías están en las dos listas.

Artículo: [ES](https://nicolasforero.pages.dev/escritos/dashboard-decision/) · [EN](https://nicolasforero.pages.dev/en/writing/dashboard-decision/).

## Correrlo

```bash
uv sync
uv run pytest -q
uv run python -m src.lead_scoring
uv run python -m src.tablero_decision
```

## Lo que no hace

- El lead scoring usa una sola campaña de un solo banco y un producto; no sabe nada del vendedor, del guion ni del costo de cada llamada.
- La lista de la decisión favorece a las alcaldías grandes por construcción: prioriza por volumen en juego, que es una elección, no un hallazgo.
- Ninguno de los dos mide el efecto de usar la herramienta; eso requiere un experimento con el equipo.
