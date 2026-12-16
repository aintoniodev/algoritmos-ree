# Prerregistro 4: el modelo de la ronda 3 sustituye a gridfc en la víspera y abre un intradía nuevo

Escrito el 2026-12-16. Se confirma en git, en `main`, antes de la primera emisión a la que se aplica.
`PREREG.md`, `PREREG-2.md`, `PREREG-3.md`, `PREREG-intraday.md` y `PREREG-intraday-rich.md` no se editan. Este
fichero dice qué cambia y por qué, como exigen.

## Qué ha cambiado en la víspera

`gridfc/` emite otro modelo. Ya no es el mismo previsor con otro código, así que la prueba es distinta:

- **Pool nuevo** del blend anidado (`gridfc/stack.py`): la ridge se sustituye por una bolsa de tres ridges
  (`gridfc/regridge.py`) sobre la demanda pasada llevada a la definición con autoconsumo (`gridfc/regime.py`,
  pendiente de 8 % al año) y la solar antigua rellenada para el entrenamiento (`gridfc/adapt2.py`). La red y el
  GBM son los de F1, con sus capas de corrección (a2post).
- **Postprocesos** (`gridfc/posts.py`): un ancla, 0,9 · blend + 0,1 · media de los miembros recortados a la
  mediana ± 1 %, y la corrección de días especiales, entrenada solo con días anteriores.
- La hora de emisión (09:50), los datos de entrada y el formato de `live/AAAA-MM-DD.csv` no cambian. `gridfc_mw`
  pasa a ser la previsión nueva.
- Cada emisión escribe además `live/series/AAAA-MM-DD.csv`, de solo añadir: el blend de `PREREG-3.md` tal como se
  habría emitido, el blend F1, sus tres miembros y el blend nuevo antes de los postprocesos. Lo usa el intradía
  nuevo y permite seguir puntuando el modelo anterior como referencia. Lleva también `g4_mw`, la segunda base del
  intradía (ridge_v2 mensual).

## Qué consecuencia tiene en la víspera

- **La cuenta de días empieza de cero** con la primera previsión emitida a las 09:50 después del commit que junta
  este fichero en `main`: la del **2026-12-18** (`COUNT_FROM` en `gridfc/live.py`), emitida el 2026-12-17 a las
  09:50. Si el commit llega después de esa emisión, la fecha se corre al día siguiente y se dice en el commit.
- Las previsiones contadas con `PREREG-3.md` se puntúan y se informan aparte. No se suman.
- Todo lo demás de `PREREG.md`, `PREREG-2.md` y `PREREG-3.md` sigue igual: emisión, prueba de fecha por commit,
  métrica, 30 días puntuables, meta de 240 MW, rivales (Prevista de REE, OpenSTEF y la D+1 de REE, indicador
  1775, con la escala corregida), bootstrap por semanas, Diebold-Mariano y reglas.
- Secundario, sin regla: el blend de `PREREG-3.md` (`old_blend_mw`) sobre los mismos días, para medir en vivo lo
  que añade el modelo nuevo.

## Expectativa declarada de antemano en la víspera

Backtest anidado reproducido con el código de este commit (`uv run python -m gridfc.stack backtest`), MAE en MW:

| | 2021-04 a 2026-11 | 2024-01 a 2026-11 |
|---|---|---|
| ronda 3, regla de producción | 362,5 | 363,3 |
| blend de `PREREG-3.md` | 397,8 | 418,4 |

Frente a la D+1 de REE con la escala corregida, sobre 49.182 horas de 2021-04 a 2026-11: ronda 3 362,5 MW, REE
407,4 MW. Diferencia +44,9 MW [+32, +58], p = 1e-11. La ronda 3 gana el 60,9 % de los días. Por años, REE iba por
delante en 2021 y 2022 (por 6-7 MW), y la ronda 3 gana desde 2023, con la mayor ventaja en 2024-2025 (89-110 MW).

**Límite conocido, declarado.** Los ajustes los eligió una búsqueda con agentes sobre 2021-2023 y se comprobaron en
2024-2026. Las semanas ocultas (semana ISO múltiplo de 4) se reservaron, pero ya se miraron dos veces para la
víspera, con F1 y con la ronda 3. En esas semanas la ronda 3 saca 359,3 MW frente a 383,4 MW de REE: +24,2 MW
[+1, +46], p = 0,031. Conserva el 45 % de lo que ganaba a F1 en las semanas vistas. Esa es la cifra honesta.

Lo esperable con 30 días: **gana a la D+1 de REE** por unos 20-45 MW, pero 30 días pueden no bastar para
p < 0,05, y entonces es "no concluyente". La meta de 240 MW **no** se cumple y la Prevista de REE, que se rehace a
horas vista, sigue ganando. La prueba se hace igual.

## Intradía: core se retira, rich sigue y entra el modelo de la ronda 3

- **core** (`PREREG-intraday.md`) deja de emitir con este commit. Sus emisiones anteriores se puntúan y se informan
  aparte, con su regla, sobre los días que haya.
- **rich** (`PREREG-intraday-rich.md`) sigue emitiendo sin cambios en `live/intraday-rich`. Su prueba contra core
  termina con las emisiones que haya y se informa aparte. Desde aquí rich es el rival del intradía nuevo.
- La prueba de rich frente a core (`PREREG-intraday-rich.md`, del 2026-12-22 al 2027-01-20) se queda sin
  emisiones de core en su periodo. Se declara **sin datos**. Sus comparaciones con la Prevista de REE a la hora de
  emisión se siguen informando.
- **Intradía de la ronda 3** (`gridfc_intraday/r3.py`, `live_r3.py`): corrige la víspera emitida de la ronda 3 (`gridfc_mw`)
  para las 6 horas siguientes. Es la media de seis ridges por hora de emisión y horizonte sobre las variables de rich,
  la base g4 y rampas con retardos de 1, 2, 7 y 14 días, más LightGBM sobre el residuo de la ridge, más la mitad de un sesgo EWMA (vida media de 14 días) por hora de emisión y horizonte desde el 2025-12-11. Se
  reajusta cada mes (ridge) y cada trimestre (GBM) con su propio temporizador, solo con datos anteriores.
  - Emisión cada hora a las HH:50 Europe/Madrid, h = 1 a 6, con las muestras de 5 minutos selladas hasta las HH:35,
    la previsión de la víspera tal como se emitió (`live/D.csv`) y sus series (`live/series/D.csv`). Lo posterior se
    descarta.
  - Prueba de fecha: un fichero `AAAA-MM-DD/HHMM.csv` por emisión en su rama, con commit y push. A tiempo si el
    commit es anterior a las HH+1:00. No se sobrescribe nunca.
  - Periodo: emisiones con hora de emisión entre el **2027-01-01 00:00 y el 2027-01-30 23:59** (30 días,
    `R3_START`). Es la primera hora en la que los retardos de 14 días salen todos de series emitidas de verdad (la
    primera es la del 2026-12-18). Lo anterior es ensayo y no cuenta. Si `COUNT_FROM` se corre, `R3_START` se corre
    igual.
  - **Regla primaria, h = 1, ronda 3 frente a rich**: gana si su MAE es menor y Diebold-Mariano sobre la diferencia
    diaria (Newey-West con 7 días, Harvey-Leybourne-Newbold, bilateral) da p < 0,05. MAE menor con p ≥ 0,05: "no
    concluyente". MAE mayor: pierde.
  - Secundario, la misma regla sin corrección por comparaciones múltiples: h = 2 a 6 frente a rich, y h = 1 y 2
    frente a la Prevista de REE a la hora de emisión.

## Expectativa declarada de antemano en el intradía

En las semanas ocultas, que se miraron una sola vez para el intradía, MAE en MW:

| h | rich | ronda 3 | mejora |
|---|---|---|---|
| 1 | 163,5 | 149,8 | 8,4 % |
| 2 | 238,9 | 217,2 | 9,1 % |
| 3 | 283,2 | 257,8 | 9,0 % |
| 6 | 342,5 | 316,2 | 7,7 % |

Conserva el 80 % de lo que ganaba en las semanas vistas. Reproducido con el código de este commit
(`uv run python -m gridfc_intraday.r3_run backtest --variant production`), semanas vistas, emisiones de 2024-01 a
2026-11, MAE en MW: 147,0 / 213,7 / 252,9 / 277,5 / 294,3 / 307,3 para h = 1 a 6, frente a 147,1 / 213,6 / 252,7 /
277,3 / 294,1 / 307,2 de la investigación. La emisión en vivo coincide con el backtest (0,0 MW en cinco emisiones
repetidas sin red, dos de ellas en cambios de hora). Espero que la ronda 3 gane a rich en h = 1 por unos 10-15 MW, con la misma reserva de los 30 días.

## Límites operativos, declarados

- La emisión de las 09:50 tarda ahora 150-300 s con los modelos ya ajustados (antes, alrededor de 1 minuto). Cabe
  antes de las 10:00, con menos margen.
- La emisión intradía tarda de 1 a 44 s. El reajuste mensual va en un temporizador aparte para no pasarse del
  tiempo máximo de la emisión.
- En la hora repetida del cambio de hora de otoño, el sesgo puede diferir algo del backtest.
- El GBM de la caché de producción difiere del de la investigación en 76 MW de media por miembro. Mueve el
  resultado final menos de 1 MW. Cuenta la emisión en vivo.
