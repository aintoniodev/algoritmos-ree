# Prerregistro: previsión de medianoche

Escrito el 2026-12-22. Se confirma en git, en `main`, antes de la primera emisión que cuenta. Ningún otro fichero
`PREREG*.md` se edita.

MIDNIGHT_START: 2027-01-01

## Qué se emite y cuándo

Una segunda previsión de la demanda peninsular del día D, hora a hora, emitida **el día anterior a las 23:50** (hora de
Madrid). La de las 09:50 (`PREREG-6.md`) sigue igual y con su cuenta: esta no la sustituye. Sale catorce horas más
tarde y su ventaja viene sobre todo de esas catorce horas de datos, no de un modelo mejor a la misma hora.

- **El número publicado es MID** (`mid_mw`). No usa ninguna previsión de REE.
- Al lado se guardan, para compararlas, `midree_mw` (MID con la D+1 de REE, indicador 1775 de ESIOS), `simple_mw`,
  `k2_0950_mw` (la previsión de las 09:50, sin tocar) y cada miembro.
- Cada emisión escribe en la rama `live/midnight` `AAAA-MM-DD.csv`, `weather/AAAA-MM-DD.csv` (la meteorología leída) y,
  la primera vez de cada mes, `weights/AAAA-MM.csv` (los pesos). Lo emitido no se reescribe.

### El modelo (`gridfc_midnight/`)

1. **Corrección.** Una ridge por hora corrige una previsión de la mañana con los errores relativos que ya se le conocen
   a las 23:50. Se aplica a la previsión de las 09:50, a su red neuronal, a su LightGBM y a la 1775. **SIMPLE** es la
   previsión de las 09:50 corregida, y nada más.
2. **Ridge con filtro de Kalman**, la de `PREREG-6.md` con los mismos parámetros, recalculada a las 23:50: ve la demanda
   hasta las 22 h de D-1 en vez de hasta las 8 h, y meteorología a 24 h en vez de a 48 h.
3. **Mezcla.** La media ponderada de la ridge de Kalman y las tres previsiones de la mañana corregidas, con pesos no
   negativos que se eligen el día 1 de cada mes, por separado para las horas 0 a 6 y 7 a 23.
4. **Las seis primeras horas** se mezclan con la emisión de las 23:50 del intradía de la ronda 3, con un peso por hora
   que también se reajusta cada mes. El resultado es **MID**. **MIDREE** es lo mismo con la 1775 corregida como quinto
   miembro.

Los ajustes de cada mes solo leen días anteriores en dos o más al día 1. Los parámetros no se vuelven a buscar.

## Qué se sabe a las 23:50

| dato | qué se usa | cuándo está publicado |
|---|---|---|
| demanda de D-1, horas 0 a 22 | medias horarias completas | unos 10 minutos después de cada muestra (medido en la API) |
| demanda de D-1, hora 23 | solo muestras de 23:00 a 23:35, multiplicadas por la mediana de 14 días de (hora entera / esas muestras) | la última, con unos 5 minutos de margen |
| meteorología de D hasta las 17 UTC | previsión a 24 h (Open-Meteo, cuatro modelos) | GFS tarda de 5 h 26 a 6 h 02 desde la pasada, ECMWF 7 h 08, ARPEGE hasta 5 h 16 (medido el 2026-12-22, una pasada) |
| meteorología de D de 18 a 22 UTC | previsión a 48 h, como a las 09:50 | la pasada de las 18 UTC aún no ha salido |
| previsión de las 09:50, su red y su LightGBM | lo emitido | esa mañana |
| ESIOS 1775 (solo MIDREE) | la D+1 de REE | hacia las 10:30 de D-1 |
| intradía de la ronda 3 | su emisión de las 23:50 | hay que esperarla: el 21 de diciembre se confirmó a las 23:50:53 |

La hora 23 medida de D-1 no se lee nunca: entra en el filtro un día después. `gridfc_midnight/cut.py` reúne el corte y
detiene la emisión si algún dato es posterior. `tests/test_midnight.py` corrompe todo lo que hay después del corte y
exige la misma previsión bit a bit.

## Si falta algo

Todo queda en la cabecera del fichero (`notes`).

- **La emisión de la ronda 3 a las 23:54**: las seis primeras horas salen sin ella.
- **La meteorología a 24 h**: se usa la de 48 h.
- **La 1775**: solo cambia MIDREE, donde la ridge de Kalman ocupa su sitio.
- **La ridge de Kalman, la red o el LightGBM**: se publica SIMPLE en `mid_mw`, con `published: SIMPLE`. Ese día cuenta.
- **La previsión de las 09:50**: no hay previsión de medianoche y salta una alerta.
- **La preparación de las 23:20**: la hace la propia emisión, en más o menos un minuto. Si además se
  ha perdido el estado del filtro, puede salir tarde.

**A tiempo** quiere decir que el commit de la emisión es anterior a las 00:00 de D. Una emisión tardía se escribe igual,
marcada `late: True`, no entra en la cuenta y se informa aparte.

Medido el 2026-12-22 en la máquina de producción, muy cargada (carga de 33 a 48 en 12 núcleos) y con la prioridad más
baja: la preparación tarda de 19 a 34 s y 1,2 GB de memoria, y el cálculo de la emisión de 2 a 5 s. El primer día de cada
mes se suma el ajuste (de 72 a 108 s). Si se pierde el estado del filtro hay que recalcular toda la historia: de 3 a 5
minutos y 2,6 GB, o unos 10 minutos con una carga de 90, lo que haría tardía una emisión sin preparación. La emisión espera hasta las 23:52 la última muestra y hasta las 23:54 la ronda 3, así que lo normal es
que se confirme hacia las 23:51 y, sin la ronda 3, a las 23:54.

**Noches perdidas que se esperan: ninguna o una de cada 30 por tardanza, y una o dos de cada 30 por estar la máquina
apagada** (en las 38 noches anteriores a este fichero estuvo apagada a las 23:50 dos veces). No se recuperan: la cuenta se
alarga hasta tener 30 días.

## La prueba

Cuentan los primeros **30 días** desde `MIDNIGHT_START` emitidos a tiempo y con todas sus horas medidas. Se puntúa con
`uv run python -m tools.score_midnight`, que no escribe nada. La métrica es el MAE horario en MW contra la demanda medida
de apidatos.

**Regla principal: MID contra la previsión de las 09:50, los mismos días.** Con la diferencia diaria de MAE,

- **gana** si MID tiene menos error y la prueba t emparejada de una cola da p < 0,05;
- **pierde** si MID tiene igual o más error;
- **no concluyente** en el resto.

No se usa el retardo de 7 días de otras pruebas porque la diferencia diaria apenas tiene memoria (autocorrelación de un
día a otro 0,05 en el backtest), y con él la prueba perdería parte de su potencia sin necesidad.

### Por qué esta regla

Frecuencia con la que cada regla se cumple en ventanas de 30 días vistos del backtest de 2021-04 a 2026-11 (294 ventanas
solapadas; 46 empiezan en diciembre o enero):

| regla | todas | diciembre y enero | si MID no mejorara nada | si mejorara la mitad |
|---|---|---|---|---|
| menos error, sin prueba | 98 % | 100 % | 43 % | 84 % |
| al menos 25 MW menos | 84 % | 76 % | 15 % | 43 % |
| Diebold-Mariano de dos colas con retardo 7, p < 0,05 | 49 % | 41 % | 1 % | 11 % |
| **t emparejada de una cola, p < 0,05** | **74 %** | **72 %** | **5 %** | **24 %** |

La regla elegida es la que casi nunca aprueba a un modelo sin mejora y aun así aprueba tres de cada cuatro veces al que se
promete. **Aunque la mejora sea la del backtest, hay una probabilidad de una entre cuatro de acabar en "no
concluyente".** En las ventanas la mejora va de +12 a +104 MW (percentiles 5 y 95). Las ventanas se solapan, así que son
unas 50 independientes, y las que empiezan del 1 al 12 de enero, como esta, son 11: 8 cumplen la regla.

### Secundarias, sin regla

- **MIDREE contra MID**: qué añade la previsión de REE. Es la comparación que decide si más adelante merece otra prueba.
  30 días no bastarán para verlo: en el backtest cumpliría una regla como la de arriba en el 23 % de las ventanas.
- **MID contra SIMPLE**: qué añade todo lo que no es la corrección.
- **MID contra lo último que REE prevé antes de medianoche**: 460 y 2563 de ESIOS en nuestra captura de las 23:52, dos
  minutos después de la nuestra. Se puntúan como la 1775 en la víspera: error relativo contra la demanda medida de ESIOS,
  pasado a MW de apidatos y multiplicado por el factor horario de `esios_scale.csv`. La 2563 no incluye el autoconsumo,
  así que parte de su error puede ser de definición. Es la conversión más favorable a REE: usa la razón entre las dos
  medidas de ese mismo día, que nadie conoce de antemano. Esta comparación no tiene historia: hay capturas desde el 14 de
  diciembre de 2026 (460) y el 21 (2563).

## Resultados en el backtest

Con el código de este commit y los históricos de producción (`uv run python -m gridfc_midnight.run backtest`), cada mes con
sus propios ajustes, semanas vistas, MAE en MW. Entre corchetes, intervalo al 95 % por bootstrap de bloques semanales.

| | 2021-04 a 2026-11 | 2024-01 a 2026-11 | julio a noviembre de 2026 | diciembre | enero |
|---|---|---|---|---|---|
| 09:50 | 351,1 | 355,4 | 415,0 | 421,4 | 414,7 |
| SIMPLE | 314,8 | 320,9 | 370,6 | 387,5 | 389,7 |
| **MID** | **300,9** | **308,4** | 355,9 | 357,9 | 374,2 |
| MIDREE | 293,0 | 307,8 | 348,5 | 335,7 | 352,3 |
| MID contra 09:50 | +50,2 [+43,5, +57,1] | +47,0 [+37,9, +56,3] | +59,1 [+27,8, +91,7] | +63,4 [+38,4, +90,2] | +40,5 [+20,4, +59,5] |
| MID contra SIMPLE | +13,9 [+10,0, +17,9] | +12,5 [+8,2, +16,9] | +14,7 [−1,5, +31,1] | +29,5 [+5,7, +56,3] | +15,5 [+0,3, +33,5] |
| MIDREE contra MID | +8,0 [+4,6, +11,4] | +0,7 [−2,4, +3,8] | +7,4 [+2,0, +13,3] | +22,3 [+3,8, +41,5] | +21,9 [+2,0, +45,4] |

La mejora es mayor a primera hora (de 240 a 126 MW en la hora 0) y sigue siendo de 41 a 52 MW de las 12 a las 23.

Con los miembros de la investigación el código reproduce sus previsiones con diferencia cero en las tres. Con los
históricos de producción MID difiere 12 MW de media por hora y el MAE no se mueve más de 2,1 MW en ningún periodo de la
tabla. La diferencia viene de tres sitios: el LightGBM de la caché de producción, ya declarado en `PREREG-4.md`; la
previsión de las 09:50, reconstruida con esa caché; y, en MIDREE, una semana de mayo de 2022 de demanda de ESIOS que
faltaba en la tabla de la investigación.

**Lo esperable en 30 días de enero es una mejora de unos 40 MW**, con mucho ruido, sobre la previsión de las 09:50.

## Límites conocidos, declarados

- **Las cifras son optimistas.** Alrededor del 93 % de las horas puntuadas se usaron también para elegir entre unas 25
  variantes. El único tramo que no intervino es julio a noviembre de 2026.
- **Las semanas ocultas no se han consultado** para esta previsión.
- **No se ha medido lo que tarda ICON** en publicarse. Se supone que menos de 7 horas. Toda la meteorología a 24 h vale
  unos 2 MW.
- La meteorología a 24 h anterior a febrero de 2024 es solo de GFS.
- La demanda del backtest es la que la API devuelve hoy, no la que devolvía cada noche.
- Los pesos mensuales pueden saltar cuando dos miembros se parecen. Con los históricos de producción hay meses, como
  enero de 2023, en que MIDREE se separa 27 MW de media de la investigación por ese motivo y por la semana de ESIOS.
- La red, el LightGBM y los pesos separados por tramo horario no demuestran por separado que aporten.
- Hasta el 22 de diciembre de 2026 los históricos de las 09:50 son reconstruidos con el modelo de `PREREG-6.md`; desde
  el 23 son los emitidos.

## Qué pasa si cambia otra cosa

La previsión de medianoche tiene su propia entrada, `midnight`, en `tools/frozen.lock`. Cualquier cambio en
`gridfc_midnight/` o en `uv.lock` pide un prerregistro nuevo y reinicia su cuenta, y solo la suya.

También importa código de `gridfc/` y lee las emisiones de la ronda 3. Como hizo `PREREG-3.md` con el intradía, **un cambio
en `gridfc/` o en `gridfc_intraday/` no reinicia esta cuenta por sí solo**: el guardián no lo exige. Pero el prerregistro
que haga ese cambio tiene que medir cuánto mueve la previsión de medianoche y decirlo. Si cambia el modelo de Kalman o su
diseño, que esta previsión comparte, tiene que mover también `MIDNIGHT_START`. Cambiar la previsión de las 09:50 cambia
además al rival de la regla principal, así que en ese caso la cuenta empieza de nuevo.

Nada de esto toca la víspera, rich ni la ronda 3: sus ficheros, sus fechas y sus cuentas no cambian. Los trabajos de
medianoche tienen la prioridad más baja de la máquina, para no retrasar las emisiones de las 23:50.
