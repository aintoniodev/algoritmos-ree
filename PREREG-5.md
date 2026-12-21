# Prerregistro 5: una ridge con filtro de Kalman entra como cuarto miembro de la víspera

Escrito el 2026-12-21. Se confirma en git, en `main`, antes de la primera emisión a la que se aplica.
`PREREG.md`, `PREREG-2.md`, `PREREG-3.md`, `PREREG-4.md`, `PREREG-intraday.md` y `PREREG-intraday-rich.md` no se
editan. Este fichero dice qué cambia y por qué, como exigen.

## Qué cambia en la víspera

- **Un miembro más en el blend anidado** (`gridfc/stack.py`, `POOL`): `r3_kalman`, una ridge por hora con filtro de
  Kalman (`gridfc/kalman.py`). Usa el mismo diseño que la bolsa de ridges de `PREREG-4.md` (término de tendencia de
  pendiente 0,08, sin rellenar antes de 2024 y rellenado con observaciones desde 2024-01-01). Sus coeficientes son el
  estado del filtro: parten de la ridge ajustada hasta el inicio de cada tramo (vida media de 1.460 días, alfa 3, sin
  el confinamiento de 2020) y se actualizan **cada día** con las demandas medidas de los días <= D-2. El ruido de
  proceso es distinto para la ordenada (5e-9), la radiación (5e-8) y el resto (4e-10), con varianza de observación
  4e-4 y un peso de Huber (c = 3) para las innovaciones grandes. Va sin a2post: aplicarlo encima corrige dos veces.
- Los pesos se eligen igual que antes: selección voraz mensual sobre los meses anteriores, con la ventana elegida por
  su historial. Los otros tres miembros no cambian.
- **Los postprocesos son los mismos** (ancla y días especiales de `PREREG-4.md`) y siguen leyendo solo los tres
  miembros de `PREREG-4.md` (`POST_MEMBERS`). El nuevo miembro entra en el blend, no en el ancla.
- En la emisión de las 09:50 el filtro se recalcula entero desde 2024-01 sobre los datos publicados a esa hora. No
  se guarda ningún estado. La previsión de D lee demanda medida hasta D-2 y los datos de entrada del propio D.
- La hora de emisión, los datos de entrada y el formato de `live/AAAA-MM-DD.csv` no cambian. `gridfc_mw` pasa a ser la
  previsión nueva. `live/series/AAAA-MM-DD.csv` gana dos columnas: `r3_kalman_mw`, el miembro nuevo, y
  `prereg4_mw`, la previsión de `PREREG-4.md` tal como se habría emitido (blend de tres miembros con los mismos
  postprocesos). `r3_blend_mw` es ahora el blend de cuatro miembros antes de los postprocesos.

## Por qué

Sobre la ronda 3 de `PREREG-4.md` (su blend de investigación, con postprocesos), MAE en MW, cambio positivo = mejora.
Las configuraciones se declararon antes de puntuar, ajustadas solo con datos hasta 2026-06-30.

| | semanas vistas | semanas ocultas (una sola mirada) |
|---|---|---|
| 2021-04 a 2026-11 | 363,3 → 354,9 (+8,4 [+5,6, +11,2]) | 359,07 → 352,25 (+6,83 [+3,70, +10,14]) |
| 2024-01 a 2026-11 | 363,0 → 359,2 (+3,9 [+1,4, +6,4]) | +4,77 [+1,71, +8,23] |
| julio a noviembre de 2026 | −2,5 [−9,3, +3,4], ruido | +7,02 |
| diciembre | +15,1 [+3,2, +29,5] | +15,2 |

Intervalos al 95 % por bootstrap de bloques semanales. El miembro nuevo se lleva de media el 45 % del peso del blend
y sigue con el 35 % en el segundo semestre de 2026.

## Qué consecuencia tiene

- **La cuenta de días de la víspera empieza de cero** con la primera previsión emitida a las 09:50 después del commit
  que junta este fichero en `main`: la del **2026-12-23** (`COUNT_FROM` en `gridfc/live.py`), emitida el 2026-12-22 a
  las 09:50. Si el commit llega después de esa emisión, la fecha se corre al día siguiente y se dice en el commit.
- Las previsiones contadas con `PREREG-4.md` (del 2026-12-18 al 2026-12-22) se puntúan y se informan aparte. No se
  suman.
- Todo lo demás de `PREREG.md`, `PREREG-2.md`, `PREREG-3.md` y `PREREG-4.md` para la víspera sigue igual: emisión,
  prueba de fecha por commit, métrica, 30 días puntuables, meta de 240 MW, rivales (Prevista de REE, OpenSTEF y la
  D+1 de REE, indicador 1775, con la escala corregida), bootstrap por semanas, Diebold-Mariano y reglas.
- Secundario, sin regla: `prereg4_mw` sobre los mismos días, para medir en vivo lo que añade el miembro nuevo.

## El intradía no cambia

El intradía de la ronda 3 (`gridfc_intraday/`) no lee el pool de la víspera. Lee la previsión emitida (`gridfc_mw`)
y las series F1 de `live/series/`, que siguen igual. Desde el 2026-12-23 corrige la previsión nueva con los modelos
ya ajustados. No se toca su código, y `R3_START` (2027-01-01) sigue donde está: lo fijaban los retardos de 14 días
de las series emitidas desde el 2026-12-18, y esas series se siguen emitiendo sin hueco. rich tampoco cambia.

## Expectativa declarada de antemano

Backtest anidado reproducido con el código de este commit (`uv run python -m gridfc.stack backtest`), semanas vistas,
MAE en MW:

| | 2021-04 a 2026-11 | 2024-01 a 2026-11 |
|---|---|---|
| regla de producción, cuatro miembros | 354,5 | 359,1 |
| regla de producción de `PREREG-4.md` (`prereg4_mw`) | 362,5 | 363,3 |

Con los miembros de la investigación, este código reproduce la previsión final de la investigación hora a hora
(diferencia máxima 0,000 MW de 2021-04 a 2026-11). El miembro de Kalman de producción es idéntico al de la
investigación (0,000 MW). La reconstrucción con la caché de producción difiere en 10 MW de media por hora. La
diferencia viene del GBM de la caché de producción, ya declarado en `PREREG-4.md`: con el GBM de la investigación
baja a 0,02 MW de media. El camino de tres miembros reproduce las cifras de `PREREG-4.md` (362,5 y 363,3).

**Límite conocido, declarado.** Las semanas ocultas ya se habían mirado dos veces para la víspera (`PREREG-4.md`).
Esta es la tercera mirada, de una sola vez y con la configuración ya fijada, así que pierden algo de valor como
prueba limpia. Lo esperable con 30 días: unos 5-8 MW menos de error que el modelo de `PREREG-4.md`. Es poco para que
cambie el veredicto frente a la D+1 de REE, la meta de 240 MW o la Prevista de REE tal como los anticipa
`PREREG-4.md`. La prueba se hace igual.

## Límites operativos, declarados

- El filtro tarda 13-25 s en cada emisión (desde 2024-01, sobre un diseño que ya se construye para la bolsa de
  ridges). La emisión de las 09:50 sigue cabiendo antes de las 10:00.
- El diseño compartido escala la referencia nocturna con la media de todo el conjunto de datos, y en vivo el conjunto
  acaba en la emisión. Las ridges no notan esa escala, pero el peso de Huber del filtro sí. El miembro emitido difiere
  del backtest hasta 0,2 MW (medido en cinco días de 2024 a 2026). No entra ningún dato posterior a la emisión. Cuenta
  la emisión en vivo.
