# gridfc intradía `rich`: evaluación anidada (2026-12-14)

Modelo de investigación, **fuera de la prueba prerregistrada**. `core.py` no cambia: la prueba de
`PREREG-intraday.md` sigue con el ridge de 6 variables. `rich` solo corre en ensayo
(`uv run python -m gridfc_intraday.live --model rich --dry-run`, escribe en `data/intraday-dry-run/rich/`). En vivo desde el 2026-12-14, en paralelo a core: `PREREG-intraday-rich.md`.

Mismo instante de emisión (HH:50), mismo corte (muestras de 5 min hasta HH:35), mismos objetivos (H+1..H+6) y
mismo walk-forward que `backtest.py`: el mes M se ajusta con las horas de emisión H con H + 6 h < M-01 00:00 Madrid.
Lo que cambia: error de 5 min contra una base suavizada dentro de la hora, las 8 muestras de la hora y las 3
últimas de la anterior, pendientes, rampas de la base hasta H+6, retardos horarios hasta una semana, error de la
hora objetivo hace 1 y 7 días, calendario. Un ridge estandarizado por (hora local, h), con toda la historia
anterior al mes, ponderada por antigüedad. Código en `gridfc_intraday/rich.py`. Experimento en
`research/intraday_rich_exp.py` (unos 13 min, 4 hilos).

## Resultado

MAE en MW, 2022-04 a 2026-11, 40.416 horas de emisión, las mismas horas para todos. REE = Prevista **final**,
que es el mejor caso para REE.

| | h1 | h2 | h3 | h4 | h5 | h6 |
|---|---|---|---|---|---|---|
| core (actual) | 165,7 | 236,3 | 278,9 | 306,5 | 326,0 | 339,8 |
| REE Prevista final | 226,2 | 226,2 | 226,2 | 226,2 | 226,3 | 226,3 |
| oráculo (alpha 50, vida media 500, elegidos mirando estos meses) | 153,5 | 222,1 | 264,3 | 292,6 | 312,9 | 327,5 |
| **rich anidado A** | **152,0** | **221,9** | **264,0** | **291,0** | **311,1** | **325,1** |

**Anidado A**: para cada mes M y cada h se elige, entre 48 candidatos (2 listas de variables × vida media
180/365/730/∞ días × alpha 3..1000), el de menor MAE en los 12 meses anteriores a M, contando solo objetivos que
terminan antes de M. Las previsiones de los candidatos son walk-forward desde 2021-10.

**Anidado B**: una configuración por h, fijada con 2022-04..2023-12. Se puntúa 2024-01..2026-11 sin tocar:

| | h1 | h2 | h3 | h4 | h5 | h6 |
|---|---|---|---|---|---|---|
| core (actual) | 179,3 | 255,8 | 299,8 | 326,7 | 345,7 | 359,5 |
| REE Prevista final | 254,9 | 254,9 | 254,9 | 254,9 | 254,9 | 255,0 |
| **rich anidado B** | **162,5** | **238,8** | **282,3** | **308,6** | **327,9** | **340,5** |

Diferencia = rich − rival, con IC 95 % por bootstrap de bloques semanales y Diebold-Mariano diario (Newey-West 7,
HLN), como en `backtest.py`. Negativo significa que gana rich.

| h | vs core, A 2022-04..2026-11 | DM (p) | vs REE, A | DM (p) | vs core, B 2024+ | vs REE, B 2024+ | DM vs REE, B (p) |
|---|---|---|---|---|---|---|---|
| 1 | −13,8 [−15,3; −12,3] | −16,5 (9e-57) | −74,2 [−80,2; −68,6] | −23,5 (3e-106) | −16,8 [−19,1; −14,8] | −92,4 [−99,9; −85,6] | −24,6 (2e-106) |
| 2 | −14,4 [−16,5; −12,5] | −14,0 (5e-42) | −4,3 [−10,1; +1,2] | −1,5 (0,15) | −17,0 [−19,8; −14,3] | −16,1 [−23,6; −9,0] | −4,1 (4e-5) |

h3 a h6: rich gana a core por 15 a 19 MW (p < 1e-17) y pierde con REE final por 27 a 99 MW.

h1 por año (A): 2022 134,6 frente a 139,9 de core; 2023 134,0 / 145,3; 2024 154,2 / 176,5; 2025 155,3 / 167,0;
2026 179,6 / 195,7. Gana todos los años.

## Qué cambió el número en cada comprobación

1. **Selección anidada.** No baja el número: A da 152,0 en h1, frente a los 153,5 del oráculo. La selección
   mes a mes casi siempre elige la lista `rich` con vida media 730 o ∞ y alpha 10–100. La configuración
   congelada (`intraday_rich.json`, misma regla aplicada al 2026-12-01) es `rich`, vida media 730, con alpha 10
   en h1, 30 en h2 y h3, y 100 en h4 a h6. Lo que la anidación no limpia: la lista de variables la escribió el
   oráculo después de ver 2022–2026, y solo elijo entre dos listas. B evalúa 2024+ sin tocar los
   hiperparámetros, pero no la lista. La lista corta `smooth` solo gana 2 de las 336 elecciones (mes × h).
2. **`regime` (2025-12-11), quitado.** Hay una causa: ese día REE metió el autoconsumo en "Real" (RESULTS.md).
   Pero la fecha se encontró al mirar los datos en 2026-12, así que no la tendría un sistema en vivo en 2026-01.
   Además no ayudaba: con alpha 50 y vida media 500, en h1, rich con `regime` da 154,2 y sin él 153,4. Aparte, la
   base `gridfc` ya usa una bandera de régimen en sus miembros (`R2 = B1.but(regime=True)`, `gbm_reg`). Eso
   queda fuera de este alcance porque está en `gridfc/`.
3. **Miembros del pool (`adapt_v2`, `day_mlp`, `gbm_reg`), quitados.** La caché es walk-forward:
   `data/nested/frame.parquet["gridfc"]` es exactamente la mezcla con `weights.csv` de esas tres cachés
   (máx. |dif| 1e-11), y reajustar `ridge_v2` con fechas ≤ M-01 − 2 días reproduce la caché de 2024-06 y de
   2026-03 (máx. |dif| 1e-10). El problema es otro: `live/D.csv` solo guarda la mezcla, no los miembros, así que
   en vivo no se pueden calcular sin tocar `gridfc/`. Lo que se pierde, con alpha 50 y vida media 500: h1 152,6
   con pool frente a 153,4 sin él (−0,8 MW), h2 220,7 frente a 222,3.
4. **Fugas.** `tests/test_intraday_rich.py` comprueba esto:
   - con basura tras HH:35 en Real y tras H+6 en la base, la fila de H y la emisión en vivo no cambian;
   - la fila del backtest es la misma que la de la emisión en vivo;
   - el walk-forward nunca entrena con el mes puntuado;
   - H+6 nunca llega a D+2, y cuando cae en D+1 la emisión es a las 10:00 de D o después (DST incluido);
   - una muestra que falta no tumba la emisión;
   - un apagón no entra en ninguna variable.
5. **Diebold-Mariano.** Está en las tablas de arriba. En h2, rich empata con la Prevista final en 2022–2026
   (p = 0,15) y le gana en 2024+ (p = 4e-5).

Las limpiezas de `rich` (rellenar huecos, filtrar el apagón) no mueven las puntuaciones. Mi versión de la
configuración del oráculo da 153,5 / 222,1 / 264,3 / 292,6 / 312,9 / 327,5, idéntica a su salida.

## Los tres defectos señalados de `gridfc_intraday`

- **(a) `partial` es frágil: real, y peor de lo dicho.** `partial` exige exactamente 8 muestras, e1–e3 exigen
  12, y `e24` exige las 24 horas completas. Así que una sola muestra que falte deja sin emisión hasta 24 horas.
  En 2022-04..2026-11 hay 119 horas con menos de 12 muestras (108 de ellas vacías), y el 0,91 % de las horas de
  emisión tiene alguna variable a NaN. **No se corrige en `core`** porque cambiaría el modelo prerregistrado.
  Está corregido en `rich` (se arrastra la última muestra conocida y lo que falte va a la media), y un test
  documenta que `core` sigue devolviendo NaN.
- **(b) Signo de `dif` en `backtest.py`: real, corregido.** Imprimía REE − intradía (+60), al revés que el DM
  (−19,4) y que RESULTS.md (−60). Ahora es intradía − REE, con su leyenda. Solo cambia el informe: ni las
  previsiones ni `intraday_coef.json`.
- **(c) `e24` con el apagón sin filtrar: real.** El 2025-04-28, |e24| llega a 11.080 MW, cuando la mediana es
  233. También contamina e1–e3 y los objetivos de entrenamiento. Afecta a los meses de backtest de core
  2025-05..2026-04, pero no a los coeficientes congelados (ajustados con 2025-12..2026-11). No se corrige en
  `core` por el prerregistro. En `rich` se descartan las muestras < 12 GW y los objetivos < 12 GW al entrenar.

## Límites

- REE es la Prevista final, el mejor caso para REE. La prueba en vivo de core es la que mide la Prevista a la
  hora de emisión.
- En vivo, `rich` necesita `live/D.csv` de los 8 días anteriores para los retardos de una semana. Si faltan, esas
  variables van a la media de entrenamiento.
- Un cambio de `rich` no cuenta para nada hasta que tenga su propio prerregistro.
