# Prerregistro 3: la cuenta de la víspera vuelve a empezar con el código acelerado

Escrito el 2026-12-15, antes de las 09:50, y confirmado en git antes de la primera emisión a la que se aplica.
`PREREG.md` y `PREREG-2.md` no se editan. Este fichero dice qué cambia y por qué, como exigen.

## Qué ha cambiado

El 2026-12-15 se juntó en `feat/grid-forecast` la rama `perf/10x` (commit `ce0641b`), que cambia `gridfc/`
para que vaya más rápido:

- Un hilo de BLAS dentro del ajuste de la red neuronal, `OMP_WAIT_POLICY=PASSIVE` y 2 hilos por ajuste de
  LightGBM con histogramas por columnas.
- Variables, diseño de la ridge y desviación horaria de OpenSTEF vectorizados; descargas en paralelo y sin
  pausas entre servidores distintos; lectura de los meses en caché agrupada; OpenSTEF predice solo el día D.
- Ajustes del mes en curso en hasta 4 procesos.
- Arreglo de un fallo previo: la caché de variables de `models.py` se identificaba con `id()` del conjunto de
  datos y podía devolver las variables de otro conjunto. Ahora usa una referencia débil.

También se juntó `fable/10x`, que solo añade `research/x10/`.

## Qué consecuencia tiene

Las previsiones no cambian: con el código de antes y el de ahora, las 80 × 9 predicciones mensuales del
backtest difieren como mucho 2e-8 MW, la emisión en vivo 5,8e-11 MW y el texto del informe del backtest es
idéntico byte a byte. Aun así, `PREREG.md` dice que si se cambia `gridfc/` los días emitidos con el código
nuevo forman una prueba distinta. Por eso:

- **La cuenta de días empieza de cero** con la previsión del **2026-12-16** (emitida el 2026-12-15 a las 09:50).
- La previsión del 2026-12-15, la única de `PREREG-2.md`, se puntúa y se informa aparte. No se suma.
- Todo lo demás de `PREREG.md` y `PREREG-2.md` sigue igual: emisión, prueba de fecha, métrica, 30 días
  puntuables, rivales (Prevista, OpenSTEF y la D+1 de REE con la escala corregida), reglas y expectativa
  ("no concluyente" frente a la D+1 de REE).
- `--score` aplica este corte (`COUNT_FROM` en `gridfc/live.py`) y la comparación con ESIOS usa solo los días
  contados y emitidos a tiempo.

## Límite conocido, declarado

Las previsiones de gridfc dependen en una parte en 1e13 del número de hilos de BLAS (una media de la
meteorología por población en `dataset.py`), y LightGBM puede ampliarlo a cientos de MW en algunos meses. Eso
ya pasaba con el código de antes y no se toca durante la prueba, porque cambiaría previsiones. La emisión en vivo
es la que cuenta, con los hilos que tenga la máquina en ese momento.

## Las pruebas intradía no cambian

`PREREG-intraday.md` y `PREREG-intraday-rich.md` siguen con su cuenta. No se ha tocado `gridfc_intraday/core.py`,
`rich.py` ni sus modelos congelados, y la base que usan, la previsión de la víspera de gridfc, es la misma hasta
2e-8 MW.

## Arreglo operativo, sin efecto en las previsiones

La instantánea de ESIOS de las 22:37 del 2026-12-14 escribió su fichero y después se quedó colgada 9 horas, lo
que bloqueó las siguientes hasta las 07:48 del 15. Esa de las 22:37 es la última anterior a la medianoche y tiene
la 1775 de todo el día 15, así que el rival del 15 no se pierde. Desde ahora cada tarea tiene un tiempo máximo
(`TimeoutStartSec`).
