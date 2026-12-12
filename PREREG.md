# Prerregistro de la prueba prospectiva de gridfc

Escrito y confirmado en git antes del primer día prospectivo. No se edita después. Si hay que cambiar algo,
se escribe un fichero nuevo, la cuenta de días empieza de cero y se dice.

## Qué se prueba

Que un previsor emitido la víspera a las 10:00 (hora peninsular) se equivoca menos, en la demanda eléctrica
peninsular del día siguiente, que la previsión que REE publica a pocas horas vista ("Prevista" del widget
`demanda-tiempo-real` de apidatos.ree.es).

## Modelos que se comparan

1. **gridfc**: lo que produce `uv run python -m gridfc.live` con el código del commit en el que se instala la
   tarea programada. Es el protocolo anidado de `gridfc.nested` con el conjunto de candidatos `gridfc.zoo.POOL`
   de ese commit: cada candidato se ajusta con fechas hasta el día 1 del mes menos dos días y los pesos de la
   mezcla se eligen con meses anteriores. Durante la prueba no se cambia nada de `gridfc/`. Si se cambia, los
   días emitidos con el código nuevo forman una prueba distinta y no se suman a esta.
2. **OpenSTEF por defecto** (`openstef_xgboost_2016`, OpenSTEF 4.10.0, hiperparámetros por defecto): se emite
   en la misma ejecución y queda en la misma fila del mismo fichero (`openstef_mw`).
3. **REE Prevista**: el valor que devuelve apidatos para esas horas cuando se puntúa. REE la actualiza durante
   el propio día, así que juega con horas de ventaja. No se puede congelar a la hora de emisión.

## Emisión y prueba de fecha

- Cada día, a las 09:50 Europe/Madrid, una tarea programada local ejecuta `gridfc.live`, que escribe
  `grid-forecast/live/AAAA-MM-DD.csv` (24 valores horarios del día siguiente; 23 o 25 en los cambios de hora)
  y la meteorología descargada en `grid-forecast/live/weather/AAAA-MM-DD.csv`, hace commit y push a la rama
  `feat/grid-forecast` de `origin`.
- La prueba de que se emitió antes es la fecha del commit en el remoto. Una previsión cuenta como **a tiempo**
  si su `issued_at` y la fecha de su commit son anteriores a las 10:00 Europe/Madrid del día de emisión.
- Una previsión emitida no se sobrescribe nunca (`gridfc.live` se niega). Un día sin fichero es un día perdido:
  no se rellena después.

## Métrica

MAE horario en MW entre la previsión y la demanda "Real" de apidatos (media horaria de las muestras de
5 minutos, hora completa), sobre todas las horas de los días puntuables. Se calcula con
`uv run python -m gridfc.live --score`.

Un día es **puntuable** si: (a) su previsión se emitió a tiempo; (b) REE ha publicado las 24 horas (23/25) de
"Real" y de "Prevista". Los días con apagón o sin dato de REE no son puntuables. Los tres modelos se puntúan
siempre en las mismas horas.

## Periodo

Empieza con la primera previsión que emita la tarea programada después de este commit. La muestra primaria son
los **primeros 30 días puntuables**. Antes de tener 30 no se declara nada. Se seguirá emitiendo después y se
informará también a los 60 y a los 90 días puntuables, como análisis secundario con la misma regla.

## Regla de decisión

Con los primeros 30 días puntuables:

- **Meta cumplida** si el MAE de gridfc es ≤ 240 MW.
- **gridfc gana a REE Prevista** si su MAE es menor y el test de Diebold-Mariano sobre la diferencia diaria de
  error absoluto (varianza de Newey-West con 7 días, corrección de Harvey-Leybourne-Newbold, bilateral) da
  p < 0,05. Si el MAE es menor pero p ≥ 0,05, el resultado es "no concluyente". Si es mayor, pierde.
- **gridfc gana a OpenSTEF** con la misma regla.
- El objetivo declarado ("equivocarse menos que la Prevista de REE") solo se da por demostrado si se cumplen a
  la vez las dos primeras condiciones.

Se informa siempre de: MAE de los tres modelos con intervalo de confianza del 95 % por bootstrap de bloques
semanales, estadístico y p de Diebold-Mariano, MAE por día, número de días emitidos, perdidos y fuera de plazo.

## Comprobación de la meteorología

`--score` compara cada instantánea meteorológica guardada en vivo con lo que devuelve el archivo de Open-Meteo
para esas mismas horas cuando tienen al menos 4 días. Si no coinciden (tolerancia 1e-6), el backtest no usó la
meteorología que había en vivo: se informa, se corrige el backtest y sus cifras dejan de valer hasta
recalcularlas. La prueba prospectiva sigue siendo válida, porque puntúa lo que se emitió.

## Expectativa declarada de antemano

En el backtest anidado (2021-04 a 2026-11) gridfc tiene un MAE de unos 400 MW y REE Prevista de unos 207 MW;
desde que REE incluye el autoconsumo en la demanda (2025-12-11), unos 450 MW frente a 270 MW. Lo esperable es
que la meta de 240 MW **no** se cumpla y que gridfc pierda frente a la Prevista. La prueba se hace igual.
