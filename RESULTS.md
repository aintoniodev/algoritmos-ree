# gridfc: previsión D+1 de la demanda peninsular, emitida D-1 a las 10:00

## Antes de empezar: qué entiendo que quieres y cómo de loco es

**Lo que entiendo.** Quieres un previsor de demanda peninsular que, con lo que se sabe la víspera a las 10:00,
se equivoque menos que la previsión que REE publica a pocas horas vista, y quieres que eso quede demostrado de
la única forma que no admite trampas: prediciendo días que aún no han ocurrido, con la fecha del commit como
testigo. El problema de fondo es la credibilidad del número. La primera fase dio 368 MW en validación y 480 MW
en test: el modelo se había elegido mirando seis meses. Por eso pides dos cosas a la vez: un backtest en el
que ninguna decisión pueda ver el mes que se puntúa, y una prueba prospectiva prerregistrada.

**Cómo de loco es.** Mucho. 240 MW es un 0,8 % de la demanda media. Para llegar habría que ganar, con 14 a
38 horas de antelación, a la previsión que el operador del sistema refresca a horas vista con toda su
telemetría, que en este mismo backtest tiene 207 MW de MAE (257 MW desde julio de 2025). La literatura sobre
previsión D+1 de demanda nacional sitúa a los buenos modelos entre el 1 % y el 1,5 % de MAPE; la meta pide
bastante menos que eso. Mi estimación antes de empezar era que no se llegaría, y no se ha llegado.

**Compromisos reales:**

1. **El backtest anidado deja de ser virgen en cuanto se itera sobre él.** El protocolo elige features, modelo,
   hiperparámetros y pesos con datos anteriores a cada mes, pero la lista de candidatos la escribo yo, y la he
   escrito después de ver errores de 2021 a 2026. "Iterar hasta llegar" sobre el número anidado es, en sí,
   una decisión manual que depende de los meses puntuados. La única medida limpia es la prospectiva.
2. **La prueba prospectiva tarda al menos 30 días** y no se puede acelerar. Hoy no hay ningún día puntuado.
3. **La meteorología es más vieja de lo que podría ser.** Para que el backtest use exactamente lo que habrá en
   vivo, uso la previsión con 48 h de antelación; en vivo existe una pasada más fresca, pero el archivo no
   permite reconstruirla para el pasado. El diagnóstico dice que cuesta poco (unos 10 MW).
4. **REE cambió la definición de la demanda el 2025-12-11** (ver abajo). Solo hay un año de datos del régimen
   que cuenta para la prueba prospectiva.
5. **La meta no se rebaja**, así que el resultado honesto es "no alcanzada".

## Resultado

**La meta de 240 MW no se alcanza en el backtest anidado.** El mejor pipeline queda en **396,5 MW**
(IC 95 % 382,7 a 411,0). Es −50,0 % frente a OpenSTEF por defecto y −5,9 % frente al gridfc anterior. REE
Prevista, a horas vista, queda en 207,1 MW: gridfc pierde por 189 MW. No hay ni un solo mes de los 68 en el que
gridfc baje de 240 MW (el mejor es 2024-11, 266 MW) ni en el que gane a la Prevista.

`uv run python -m gridfc.eval --protocol nested --from 2021-04 --to 2026-11` (salida completa en
`nested-backtest.txt`):

| Modelo | MAE (MW) | IC 95 % | MAPE | gridfc menos modelo (MW) [IC 95 %] | DM | p |
|---|---|---|---|---|---|---|
| **gridfc (anidado)** | **396,5** | [382,7; 411,0] | 1,35 % | | | |
| OpenSTEF por defecto | 793,0 | [752,2; 833,5] | 2,74 % | −396,4 [−433,0; −362,1] | −23,11 | 2,7e-105 |
| gridfc anterior (80/10/10 fijo) | 421,2 | [406,4; 437,0] | 1,43 % | −24,7 [−32,9; −17,0] | −6,36 | 2,5e-10 |
| REE Prevista (horas vista) | 207,1 | [199,4; 214,6] | 0,71 % | +189,4 [+177,2; +202,5] | +27,48 | 6,1e-142 |

49.388 horas comunes de 49.681; el 28 y 29 de abril de 2025 (apagón) quedan fuera. IC por bootstrap de bloques
semanales (2.000 réplicas, los cuatro modelos sobre las mismas semanas). Diebold-Mariano sobre la diferencia
diaria de error absoluto, varianza de Newey-West con 7 días y corrección de Harvey-Leybourne-Newbold; DM
negativo significa que gridfc tiene menos error.

En la ventana del test de la primera fase (2025-07 a 2026-11): gridfc 438,4 [408,0; 468,6], OpenSTEF 854,7,
gridfc anterior 480,5, REE Prevista 256,8.

![Backtest anidado](results.png)

### Por año, por hora y por tipo de día (MAE en MW)

| Periodo | OpenSTEF | gridfc anterior | gridfc | REE Prevista |
|---|---|---|---|---|
| 2021 (desde abril) | 741 | 394 | 355 | 118 |
| 2022 | 766 | 389 | 363 | 150 |
| 2023 | 808 | 418 | 393 | 191 |
| 2024 | 744 | 418 | 417 | 232 |
| 2025 (hasta el 10 de diciembre) | 851 | 401 | 393 | 266 |
| 2025-12-11 a 2026-11 (demanda con autoconsumo) | 839 | 500 | 449 | 268 |

| Tipo de día | OpenSTEF | gridfc anterior | gridfc | REE Prevista | Horas |
|---|---|---|---|---|---|
| Laborable | 775 | 424 | 403 | 207 | 32.824 |
| Fin de semana | 729 | 395 | 365 | 199 | 13.756 |
| Festivo nacional | 1.080 | 481 | 470 | 280 | 1.152 |
| Festivo autonómico | 1.473 | 542 | 502 | 241 | 1.416 |
| Puente | 1.587 | 523 | 409 | 191 | 240 |

Por hora local, gridfc va de 225 MW (04:00) a 555 MW (13:00); REE Prevista, de 100 MW a 294 MW. El error se
concentra entre las 10:00 y las 20:00. La tabla por mes y por hora completa está en `nested-backtest.txt`.

## Por qué no se llega

- **El error es de nivel del día, y no es meteorológico.** En el test antiguo, el error medio diario del
  gridfc anterior era de 370 MW y el de la Prevista de 96 MW. Diagnóstico con fuga (no es un modelo): dar a la
  ridge la meteorología "perfecta" del propio día D solo baja el MAE de 395,1 a 385,0 MW (2024-07 a 2025-06).
  El error de la temperatura nacional prevista a 48 h es de 0,55 °C en media diaria. Más modelos
  meteorológicos o pasadas más frescas no dan más de unos 10 MW.
- **Tres familias distintas chocan con el mismo suelo.** Ridge por hora 431, red neuronal de día entero 471,
  LightGBM 502; la mezcla anidada, 396. Lo que queda es lo que la demanda hace entre las 10:00 de la víspera y
  el día siguiente, y eso no está en los datos públicos a la hora de emisión.
- **La referencia de REE juega a otra cosa.** Ve la demanda de esa misma mañana. En 2021 su MAE era de 118 MW.
  Contra la D+1 oficial de REE (ESIOS 1775), gridfc empata: sección siguiente.

## Contra la previsión D+1 de REE (ESIOS, 2026-12-14)

La Prevista de apidatos no es el rival justo: se rehace a horas vista. Con token de ESIOS
(`gridfc/esios.py`, `uv run python -m gridfc.esios backtest`) están las previsiones propias de REE:

- **1775 "Previsión diaria D+1 demanda"**, horaria. Es el rival justo. A las 08:09 del día 14 aún no estaba
  publicada la del día 15, así que REE la emite *después* de nuestra hora de corte.
- **460 "Previsión diaria de la demanda eléctrica peninsular"**, cuartohoraria, rodante a 8 días. ESIOS guarda
  solo el último valor, sin hora de emisión, así que su histórico no sirve para comparar a la misma hora.
- **1776 "Previsión intradiaria H+3"**, y **544**, que es la Prevista de apidatos en unidades de ESIOS.

**ESIOS mide la demanda unos 6 % más baja que apidatos.** La razón entre las dos series para el mismo instante
es 0,94, con una desviación de 0,004. Es una diferencia de definición, no de error. Por eso cada previsión se
puntúa contra su propia serie real: la nuestra contra el Real de apidatos, las de ESIOS contra el real de ESIOS
(1293). El error relativo se pasa a MW en nuestra escala (|f − r| / r · y).

Comprobación de la conversión: la misma previsión (Prevista contra 544) sale 7,4 MW peor medida en ESIOS (215,6
frente a 208,1). Por eso la tabla trae también la 1775 corregida hora a hora por ese factor (0,95 a 1,00).

2021-04 a 2026-11, 49.179 horas comunes, bootstrap por semanas y Diebold-Mariano:

| Previsión | MAE eq. (MW) | gridfc menos ella [IC 95 %] | DM, p |
|---|---|---|---|
| **gridfc** | **397,0** | | |
| REE 1775 D+1, tal cual | 421,8 | −24,8 [−38,0; −11,7] | −3,72; 0,0002 |
| REE 1775 D+1, corregida | 407,4 | −10,4 [−23,4; +2,3] | −1,61; 0,11 |
| REE 1776 H+3 | 312,8 | +84,2 | +13,05 |
| REE Prevista (horas vista) | 207,2 | +189,8 | +27,45 |
| OpenSTEF | 793,1 | −396,1 | −22,99 |

Por año, MAE eq. (MW), gridfc frente a 1775 corregida: 2021, 355 y 325. 2022, 365 y 359. 2023, 393 y 388.
2024, 417 y 435. 2025, 406 y 475. 2026, 439 y 445. gridfc gana el 54,8 % de los días.

**Lectura.** Frente a la previsión D+1 oficial de REE, gridfc queda **empatado en el conjunto**, sin
diferencia significativa una vez corregida la escala. Pierde en 2021-2023 y gana en 2024-2026, y REE emite su
D+1 más tarde que nosotros. Lo que nos separa de la Prevista son las horas de información de la mañana del
propio día, no la calidad del modelo de D+1.

Pendiente de medir: a qué hora publica REE la 1775 y si la revisa. El temporizador `gridfc-esios-snap` guarda
460/1775/1776 cada 15 minutos en `data/esios/snaps/`. Además, cada emisión en vivo guarda en `live/esios/D.csv`
lo que ESIOS decía en ese momento, y lo sube en el mismo commit que la previsión. `--score` lo puntúa.

## gridfc intradía (2026-12-14)

La Prevista nos gana porque ve el propio día. `gridfc_intraday` hace lo mismo con datos públicos: cada hora a
las HH:50 corrige la previsión de la víspera con el error ya medido (muestras de 5 minutos hasta las HH:35;
apidatos las publica con unos 10 minutos de retraso). Hay una regresión por hora de emisión y horizonte.

Walk-forward 2022-04 a 2026-11, 40.416 horas, contra la Prevista **final** (el mejor caso para REE):

| h | gridfc intradía | REE Prevista final | diferencia [IC 95 %] |
|---|---|---|---|
| 1 | 165,7 | 226,2 | −60 [−66; −55], DM p = 1e-75 |
| 2 | 236,3 | 226,2 | +10 [+4; +16] |
| 3 | 278,9 | 226,2 | +53 |
| 6 | 339,8 | 226,3 | +114 |

A 1 hora gana todos los años, de 140 frente a 161 MW en 2022 a 196 frente a 268 en 2026. La prueba en vivo
(`PREREG-intraday.md`) compara con la Prevista tal como REE la muestra a la hora de emisión. Cada emisión se
sube a la rama `live/intraday` y cuenta desde el 2026-12-15.

## El hallazgo de datos: REE cambió la demanda el 2025-12-11

Releyendo los datos: desde el 11 de diciembre de 2025 la serie "Real" incluye el autoconsumo solar. "Real"
menos "Programada" pasa ese día de unos 50 MW a entre 1.200 y 3.200 MW a mediodía, y en verano de 2026 llega a
5.300 MW a las 13:00, con forma de campana solar y correlación de 0,9 con la radiación. La demanda de mediodía
de 2026 es hasta un 22 % mayor que la de 2025. La Prevista de REE sigue a la serie nueva desde el primer día.

Esto explica el salto de 368 a 480 MW de la primera fase: el modelo había aprendido que más sol es menos
demanda medida, y desde ese día ya no es así (sesgo de −500 a −750 MW a mediodía entre febrero y abril de 2026).

La corrección que funciona: la ridge parte cada columna de radiación y nubosidad en dos copias, una activa
antes del cambio y otra después, con la misma escala, de modo que la penalización lleva los coeficientes
nuevos hacia "sin dependencia de la radiación" hasta que hay datos. MAE en el régimen nuevo: 521 → 485 MW la
ridge sola; 500 → 449 MW la mezcla. La fecha del cambio es conocimiento a posteriori durante los primeros días
(el flag no tiene efecto aprendido hasta que hay datos posteriores en el entrenamiento); es legítima para la
prueba prospectiva.

## El pipeline final

`gridfc.zoo.POOL = ["adapt_v2", "day_mlp", "gbm_reg"]`. Para cada mes M, `gridfc.nested`:

1. ajusta cada candidato con fechas hasta M-01 menos dos días y predice M;
2. elige los pesos de la mezcla (selección hacia delante con reemplazo, minimizando MAE) con las previsiones
   walk-forward de los propios candidatos en los L meses anteriores;
3. elige L entre 2, 4, 8 y 12 meses según cuál habría ido mejor en los 12 meses anteriores.

Peso medio: `adapt_v2` 0,46, `day_mlp` 0,36, `gbm_reg` 0,18.

- **`adapt_v2`**: ridge por hora (24 modelos, objetivo relativo a la media de D-8 a D-2, historia desde 2016
  con vida media de 2 años, columnas solares partidas por régimen) más una corrección diaria de nivel por hora
  aprendida de sus propios errores de D-42 a D-2.
- **`day_mlp`**: red neuronal de día entero (una fila por día, 24 salidas, 256-128, tres semillas), con las
  mismas features puestas hora a hora.
- **`gbm_reg`**: LightGBM (L2, historia desde 2019) con el flag de régimen.

## Ablación: qué se ha borrado

![Ablación](ablation.png)

Cambio del MAE anidado al quitar cada pieza (positivo: la pieza ayuda), con IC 95 %. Features, sobre la ridge
por hora (431,0 MW sola); modelos, sobre la mezcla final (396,5 MW).

| Pieza | ΔMAE (MW) | IC 95 % | Decisión |
|---|---|---|---|
| Festivos autonómicos, puentes, Semana Santa | +128,7 | [109,2; 149,7] | se queda |
| Todo lo medido en D-1 (madrugada y 09:00-09:35) | +40,4 | [33,4; 48,3] | se queda |
| Muestras de 5 minutos 09:00-09:35 de D-1 | +13,2 | [9,1; 17,6] | se queda |
| Historia 2016-2018 | +8,2 | [5,0; 11,5] | se queda |
| Bloque de régimen (autoconsumo) | +6,2 | [1,3; 11,8] | se queda |
| ECMWF, ICON y ARPEGE además de GFS | +5,0 | [1,4; 8,8] | se queda |
| Radiación, nubes, humedad, viento, lluvia | +4,5 | [−0,5; 9,8] | se queda (el IC toca 0; sostiene el bloque de régimen) |
| Perfil del mismo día un año antes | +1,2 | [0,1; 2,3] | se queda |
| Último domingo y último sábado | +0,7 | [−2,0; 3,3] | **borrado** |
| Meteo de última pasada de los días de retardo | −0,4 | [−0,8; 0,1] | **borrado** |
| Niveles por bloques del día | −0,8 | [−3,1; 1,3] | **borrado** |
| Modelo `adapt_v2` | +34,2 | [27,5; 41,9] | se queda |
| Modelo `day_mlp` | +15,7 | [9,7; 21,6] | se queda |
| Modelo `gbm_reg` | +7,8 | [4,5; 11,2] | se queda |

También borrados de la mezcla: la ridge sin corrección online (+0,3 MW [−1,1; 1,6] en la mezcla de cuatro),
los dos LightGBM antiguos (`gbm_blocks`, `gbm_members`: la mezcla de ocho da 397,1 frente a 397,3 con cuatro) y
`ridge_h16`. Descartados antes de entrar: memoria corta (446 y 471 MW), corrección online con radiación (440),
ridge de día entero (peor que la ridge por hora en la criba). Las tres piezas borradas de la ridge siguen en
las features de `day_mlp` y `gbm_reg`; no he repetido la ablación sobre esos dos modelos. Los 88 intentos
están en `experiments.tsv`.

## Invariante de cero fuga

`uv run pytest`: **46 pruebas; 45 pasan y 1 se salta** (la comparación meteo en vivo frente al archivo, que
no tiene aún ninguna instantánea con 4 días). Las 27 originales siguen pasando sin tocarlas. Las 19 nuevas
(`tests/test_nested_live.py`) cubren:

- los pesos y la ventana de un mes no cambian si se corrompe toda la demanda medida desde dos días antes de ese mes;
- un pool de un solo candidato reproduce su walk-forward exacto;
- features con flag de régimen, los tres modelos del pool y la corrección online dan lo mismo con el futuro corrompido;
- **`gridfc.live`**: la previsión de un día reproducido desde la caché es idéntica cuando todo dato con marca
  posterior a la hora de emisión es basura (demanda, Prevista y Programada enteras, meteo posterior a D, meteo
  de última pasada posterior a la emisión menos 8 h). Si `live` leyera algo posterior, la previsión se movería
  y la prueba fallaría;
- `audit_asof`, que `live` ejecuta sobre cada conjunto de datos, lanza `LeakError` ante cualquiera de esos datos;
- ejecutar `live` tarde no le da datos más nuevos; `live` reproduce la previsión del backtest del mismo día; una
  previsión emitida no se sobrescribe.

### Antigüedad de la meteorología: comprobación empírica

Pregunta: ¿`previous_day2` del archivo es lo mismo que habrá en vivo a las 10:00 de D-1?

Comprobación hecha el 2026-12-12 con `uv run python -m gridfc.wxcheck`: la Single Runs API de Open-Meteo sirve
cada pasada reciente tal como se emitió; comparé, en tres ciudades y cinco días, el valor de
`temperature_2m_previous_dayN` en la hora T con la pasada iniciada en floor_6h(T − 24 h × N).

- **GFS: coincide en el 100 % de las horas** (309 de 309 para N = 2, con seis días), y para horas futuras
  coincide con la pasada más reciente que existía. `previous_day2` en T es la pasada de floor_6h(T − 48 h): para
  cualquier hora del día D, una pasada del día D-2 a las 18Z o anterior, publicada mucho antes de las 10:00 de
  D-1. Lo que `live` descarga a las 09:50 es lo que el archivo devuelve después.
- **ICON: coincide en el 100 %** para N ≥ 1.
- **ECMWF IFS 0,25°: coincide en las horas nativas (cada 3 h) y no en las interpoladas** (156 de 282). Las
  horas interpoladas mezclan con el valor de 3 horas después, que puede venir de la pasada siguiente. En
  invierno, la hora 23:00 local de D puede incorporar la pasada de las 00Z de D-1, que se publica hacia las
  07:00-08:00 UTC: antes de la emisión, pero con poco margen.
- **ARPEGE/AROME (`meteofrance_seamless`): no coincide con la regla de 6 h para N = 2** (233 de 423). Usa
  pasadas más frecuentes; no he podido establecer cuál.

Conclusión: para GFS e ICON el supuesto de la primera fase queda verificado. Para ECMWF y ARPEGE (5,0 MW de
aportación en la ablación) queda una duda acotada que la comprobación diaria resolverá: `live` guarda cada día
la meteo descargada (`live/weather/`) y `--score` la compara con el archivo a los 4 días. Si no coinciden, se
quitan esas dos fuentes y se recalcula.

### Meteorología en vivo frente al archivo: resultado (2026-12-24)

`--score` compara lo descargado en cada emisión con el archivo y dice que no coinciden en los 7 días comparados
(previsiones para el 14 al 20 de diciembre, 9.072 valores). Hay tres causas:

- **Redondeo, todos los días.** `live/weather/` se guarda con seis cifras y la tolerancia publicada es 1e-6: 2.981
  valores la superan solo por eso, y la comprobación fallará siempre.
- **Radiación de ECMWF, previsiones para el 14 al 17.** 40 valores de `sw_blend`, 2,51 W/m² como máximo. Lo emitido hasta
  el 16 difiere del archivo de hoy y lo posterior no, y al volver a pedir meses antiguos de dos ciudades solo cambia esa
  radiación: Open-Meteo la ha recalculado. Los meses guardados en `data/`, con los que se entrena, tienen la versión antigua.
- **Una pasada tardía de ECMWF, previsión para el 19.** 33 valores de temperatura y nubosidad a las 19, 20 y 22 UTC,
  0,125 °C como máximo. En vivo aún estaba la pasada anterior. Es el riesgo descrito arriba para las horas interpoladas.

Lo que cambia la previsión: 0,4 MW de media y 5,9 como máximo entre la radiación antigua y la nueva, con el mismo MAE en
esos 7 días. Es una aproximación con los modelos y pesos de diciembre, sin las correcciones finales. No están medidos el
verano, con más radiación, ni el efecto de la pasada tardía, ni el backtest completo con la radiación nueva.

**Lo que dicen las reglas y lo que se hace.** `PREREG.md` dice que, si no coinciden, las cifras del backtest dejan de valer
hasta recalcularlas, y más arriba este fichero dice que se quitan ECMWF y ARPEGE. Las dos condiciones se cumplen al pie de
la letra. Decisión del dueño, 2026-12-24: el modelo sigue como está, para no reiniciar la cuenta en curso por un efecto de
este tamaño, y **las cifras del backtest de este fichero quedan pendientes de recalcular**. La siguiente versión del modelo
descargará de nuevo la radiación, volverá a entrenar, recalculará el backtest y corregirá la tolerancia. La prueba
prospectiva no cambia: puntúa lo que se emitió.

Hasta entonces, `uv run python -m tools.score_weather` hace la comparación sin contar el redondeo. No sustituye a la
publicada.

## Prueba prospectiva

**Pendiente: cero días puntuados.** Regla, métrica y periodo en `PREREG.md` (commit anterior al primer día).

```
./install-cron.sh                          # instala la tarea: 09:25 --prepare, 09:50 emisión, Europe/Madrid
uv run python -m gridfc.live --score       # puntúa lo emitido y compara la meteo en vivo con el archivo
./install-cron.sh --remove
```

Esta máquina no tiene `crontab`; `install-cron.sh` lo usa si existe y, si no, instala el mismo horario como
temporizador de usuario de systemd. A las 09:25 `--prepare` ajusta los modelos del mes (unos 2,5 minutos el
primer día, luego nada) y a las 09:50 la emisión tarda unos 40 segundos.

Ensayo en seco del 2026-12-12 (`live/dry-run/2026-12-13.csv`, emitido a las 21:24, marcado `late`, datos
cortados a las 10:00): media 29.417 MW, punta 34.654 MW, pesos `adapt_v2` 0,525, `day_mlp` 0,25, `gbm_reg` 0,225.
`live/dry-run/` no se puntúa.

## Cómo se trabajó

No lancé los tres agentes en paralelo. El cuello de botella era el cómputo (cada candidato son 80 ajustes
mensuales y el backtest ya ocupaba los 8 hilos que me di de los 12 de la máquina), el paquete son unas 2.900
líneas con las rutas de fuga cruzando todos los módulos, y tres agentes editándolo a la vez habrían competido
por CPU y por los mismos ficheros. La auditoría de fuga por otro modelo queda para antes de instalar la tarea.

## Lo que no pude hacer o comprobar

- **La meta.** 396,5 MW frente a 240 MW. No veo camino con datos públicos sin token a las 10:00 de D-1.
- **La prueba prospectiva**: no ha empezado.
- **La comparación meteo en vivo frente al archivo** con instantáneas reales: la primera será comparable 4 días
  después de la primera emisión. Lo verificado hoy es la regla de pasadas con la Single Runs API.
- **Qué pasada usa `previous_day2` en ARPEGE/AROME**, y el margen de publicación de la pasada 00Z de ECMWF.
- **El origen oficial del cambio del 2025-12-11.** Lo infiero de los datos; no he buscado la nota de REE.
- **No explorado**: demanda por comunidad, festivos locales (San Isidro, La Mercè), previsión probabilística,
  capacidad instalada de autoconsumo como dato externo, convertir la historia anterior a la definición nueva.
- **La latencia de REE a las 09:50.** La muestra de las 09:35 puede no estar publicada; la feature admite 6 de
  las 8 muestras, así que en vivo puede promediar 7 donde el backtest promedia 8.
- **La suite tarda unos 15 minutos**, casi todo en reproducir `live` con el pool real.
- `RESULTS-fase1.md` conserva el informe de la primera fase.
