# Previsión D+1 de la demanda peninsular: OpenSTEF por defecto frente a gridfc

**Resultado: la meta de −50 % de MAE no se alcanza en test.** El mejor modelo deja el MAE de test en
480,5 MW frente a 854,7 MW de OpenSTEF por defecto: **−43,8 %**. En validación sí se superó (−54,8 %).
El test se ejecutó una sola vez y no se ha ajustado nada después de verlo, así que la cifra queda como está.

| Modelo | Validación MAE (MW) | Validación MAPE | Test MAE (MW) | Test MAPE |
|---|---|---|---|---|
| OpenSTEF por defecto (baseline, `openstef_xgboost_2016`) | 815,0 | 2,89 % | 854,7 | 2,76 % |
| Mejor modelo (`best`) | 368,2 | 1,29 % | 480,5 | 1,54 % |
| Cambio frente al baseline | −54,8 % | | **−43,8 %** | |
| REE Prevista (referencia, no comparable) | 295,8 | 1,02 % | 256,8 | 0,83 % |

Validación: 2025-01-01 → 2025-06-30 (4.279 horas). Test: 2025-07-01 → 2026-11-30 (12.420 horas).
El 28 y 29 de abril de 2025 quedan fuera del score.

![MAE mensual](results.png)

## Antes de empezar: qué creo que quieres y cómo de loco es

**Lo que entiendo.** Quieres saber si un previsor de demanda que se usa en operación real (OpenSTEF), puesto
tal cual sobre la demanda peninsular española, deja mucho error sobre la mesa, y cuánto se puede recortar con
trabajo de modelado honesto: misma hora de emisión (D-1 a las 10:00), mismos datos públicos, sin mirar el
futuro. El problema de fondo no es "ganar a OpenSTEF", sino tener una medida fiable y un modelo cuyo número
se pueda creer.

**Cómo de loco es.** Bastante, pero no absurdo. OpenSTEF por defecto es un previsor genérico para
subestaciones holandesas; sobre un país entero falla en lo que es específico de España (festivos autonómicos,
puentes, Navidad, verano). Ahí hay mucho margen. Lo difícil es el último tramo: bajar de ~1,5 % de MAPE con
información que termina a las 10:00 de la víspera y meteorología de 48-72 h de antelación.

**Compromisos reales que implica:**

1. Cuanto más fuerte sea el baseline, más cuesta el −50 %. He elegido como baseline la mejor variante de
   OpenSTEF con hiperparámetros por defecto en validación, no la más débil.
2. El test solo se puede mirar una vez. Si el −50 % se cumple en validación y no en test, no hay segunda
   oportunidad sin romper el invariante. Eso es justo lo que ha pasado.
3. La meteorología sin fuga es más vieja de lo que tendría un operador real (ver "Desviaciones").
4. La Prevista de REE no es un rival justo: se actualiza durante el día (ver más abajo).

## La medida

```
uv run python -m gridfc.eval --model <nombre>[,<nombre>...]     # validación
uv run python -m gridfc.eval --model openstef_xgboost_2016,best --test   # validación + test (ejecución final)
uv run pytest                                                   # pruebas de fuga
uv run python -m gridfc.report                                  # results.png desde las previsiones cacheadas
```

- Descarga y cachea en `data/` (REE por meses, Open-Meteo por meses). El límite de REE es de 744 horas por
  petición con `time_trunc=hour`; se pagina por mes natural. La serie "Real" existe y viene a 5 minutos; el
  objetivo es su media horaria.
- Previsión para el día D emitida a las 10:00 (hora peninsular) de D-1, 24 valores horarios (23 o 25 en los
  cambios de hora).
- **Walk-forward con reentreno mensual**, igual para el baseline y para todos los modelos. El primer modelo de
  validación se entrena con datos hasta el 2024-12-30 (último día completo ya medido cuando se emite la
  previsión del 1 de enero). Al empezar cada mes se reentrena con todo lo medido hasta dos días antes.
- El test está bloqueado en código: `month_preds` lanza `PermissionError` para meses de test sin `--test`.
  Cada evaluación de test se anota en `data/test_runs.log` (tres líneas: Prevista, baseline, `best`).

## Baseline: qué significa "por defecto" aquí

OpenSTEF 4.10.0 se instala y se ejecuta. No hace falta su base de datos. Uso su flujo documentado:
`create_forecasting_workflow(ForecastingWorkflowConfig(...))`, luego `fit` y `predict`.

Todo queda en su valor por defecto salvo lo que los datos obligan:

- `model="xgboost"`. El campo es obligatorio, no tiene valor por defecto. Probé también `lgbm` y `gblinear`
  con sus hiperparámetros por defecto; xgboost es el mejor en validación.
- `sample_interval=1h` (el defecto es 15 min; el objetivo es horario).
- `location`: Madrid, país `ES` (el defecto es una coordenada holandesa con festivos de Países Bajos).
- `mlflow_storage=None` (no hay servidor de MLflow).
- Por defecto de verdad: hiperparámetros de XGBoost (100 árboles, tasa 0,3, profundidad 6, pinball loss),
  horizonte `PT48H` (solo usa retardos de 2 a 14 días, todos medidos antes de la emisión), `predict_history`
  de 14 días, festivos, features cíclicas y de luz diurna, partición 85/15.
- Entradas: carga y temperatura prevista en Madrid (misma fuente sin fuga que mi modelo).
- Cada día se predice por separado, con la carga posterior al corte puesta a NaN y `forecast_start` igual a
  la hora de emisión.

Variantes de OpenSTEF por defecto en validación (el baseline es la mejor):

| Variante | MAE val (MW) | MAPE val |
|---|---|---|
| xgboost, carga + temperatura, historia desde 2016 (**baseline final**) | 815,0 | 2,89 % |
| xgboost, carga + temperatura, historia desde 2019 | 822,1 | 2,90 % |
| xgboost, carga + 5 entradas meteo, desde 2021-04 | 833,3 | 2,92 % |
| xgboost, carga + temperatura, desde 2021-04 | 843,8 | 2,96 % |
| xgboost, solo carga | 988,4 | 3,42 % |
| lgbm, carga + temperatura | 990,4 | 3,49 % |
| xgboost, 5 entradas meteo, solo desde 2024-02 | 1.101,5 | 3,84 % |
| gblinear, carga + temperatura | 1.721,8 | 6,02 % |

El baseline cambió dos veces durante el trabajo (833,3 → 822,1 → 815,0) porque al ampliar la historia de
entrenamiento para mi modelo se la di también a OpenSTEF, y mejoró. Las 5 entradas meteo con historia larga
no se pueden usar: el propio `CompletenessChecker` de OpenSTEF rechaza el conjunto (completitud 0,44 < 0,5).

## Mejor modelo

`best` = 80 % `ridge_h16` + 10 % `gbm_blocks` + 10 % `gbm_members`.

- **`ridge_h16`**: una regresión ridge por cada hora del día (24 modelos), sobre el objetivo relativo
  (demanda dividida por la media de los días D-8 a D-2). Entrena desde 2016 con olvido exponencial
  (vida media de 2 años). Es el salto grande: un LightGBM con las mismas features se queda en ~482 MW y la
  ridge baja a 372 MW.
- **Features** (las mismas para ridge y GBM, todas probadas contra fuga):
  - demanda: misma hora local de D-2, D-3, ..., D-28; último domingo y último sábado; perfil de la madrugada
    de D-1 (00:00-08:59) y las muestras de 5 minutos de 09:00 a 09:35; niveles por bloques de D-2, D-3, D-7;
  - calendario: festivos nacionales y autonómicos ponderados por población, puentes, Semana Santa, posición
    dentro de la Navidad, agosto, las cinco comunidades mayores por separado;
  - meteo: temperatura ponderada por población en 13 ciudades, grados-día por ciudad, inercia térmica,
    radiación, nubosidad, humedad, viento; bisagras de temperatura y cruces con día laborable.
- **GBM**: dos LightGBM (L2) con historia desde 2019, uno con meteo multimodelo y otro con GFS como base y
  ECMWF/ICON/ARPEGE como diferencias.

### MAE por mes (MW)

| Mes | `best` | OpenSTEF | REE Prevista |
|---|---|---|---|
| 2025-01 (val) | 371 | 933 | 301 |
| 2025-02 (val) | 262 | 567 | 271 |
| 2025-03 (val) | 417 | 782 | 364 |
| 2025-04 (val) | 400 | 1.039 | 317 |
| 2025-05 (val) | 392 | 804 | 267 |
| 2025-06 (val) | 360 | 762 | 253 |
| 2025-07 | 579 | 1.205 | 226 |
| 2025-08 | 425 | 982 | 225 |
| 2025-09 | 399 | 1.109 | 218 |
| 2025-10 | 371 | 518 | 236 |
| 2025-11 | 387 | 654 | 241 |
| 2025-12 | 598 | 915 | 270 |
| 2026-01 | 475 | 982 | 299 |
| 2026-02 | 550 | 584 | 266 |
| 2026-03 | 582 | 730 | 298 |
| 2026-04 | 548 | 748 | 260 |
| 2026-05 | 383 | 539 | 254 |
| 2026-06 | 369 | 788 | 257 |
| 2026-07 | 464 | 1.259 | 255 |
| 2026-08 | 530 | 891 | 267 |
| 2026-09 | 526 | 983 | 246 |
| 2026-10 | 469 | 787 | 261 |
| 2026-11 | 514 | 828 | 286 |

**Por qué el test queda por debajo de la validación.** Mi modelo empeora de 368 a 480 MW mientras que el
baseline apenas se mueve (815 → 855). Los peores meses relativos son febrero-abril de 2026, donde `best`
ronda los 550-580 MW y OpenSTEF 584-748. No he investigado la causa porque hacerlo sería ajustar sobre test.
Dos explicaciones posibles, sin comprobar: sobreajuste a la validación (elegí unas 45 variantes mirando solo
seis meses) y deriva de la demanda en 2026 que la ridge con olvido de 2 años sigue peor.

## Invariante de cero fuga

Reglas, con su comprobación:

- **Demanda**: valores horarios solo de horas que empiezan a las 08:00 de D-1 o antes; más las muestras de
  5 minutos de 09:00 a 09:35 de D-1. Medí la latencia de publicación en la API en vivo (2026-12-12, 16:37):
  la última muestra era la de las 16:20, actualizada a las 16:27. La de las 09:35 está publicada a las 10:00.
- **Meteo**: solo previsiones archivadas con 48 h de antelación (`*_previous_day2` de la Previous Runs API
  de Open-Meteo), con hora de validez dentro de D o anterior. Nunca reanálisis.
- **Meteo "tipo observación"** (serie cosida de las últimas pasadas, antelación 0-6 h): solo para horas de
  validez al menos 8 h anteriores a la emisión, es decir, para interpretar los días de los retardos.
- **Prevista y Programada de REE**: nunca son entrada.
- **Entrenamiento**: el modelo que se usa desde el día 1 de un mes se ajusta con fechas hasta dos días antes.

`tests/test_leakage.py`: **27 pruebas, todas pasan** (ejecutadas antes de la evaluación de test; el código de
modelos no cambió después). El método es corromper todo lo que las reglas prohíben (demanda posterior al
corte, meteo posterior a D, Prevista entera, muestras de 5 minutos del propio D) y exigir que las features y
las previsiones de D salgan idénticas. Cubre:

- las features en 7 fechas, incluidos cambios de hora y festivos, y todas las configuraciones usadas;
- ajuste más previsión de extremo a extremo para las cuatro configuraciones del modelo final y para OpenSTEF;
- que el detector salta de verdad con un retardo de 24 h sin corte;
- la ventana de 5 minutos (termina en 09:35), el bloqueo del test y la exclusión del apagón.

## Desviaciones del encargo

1. **Previous Runs API en lugar de Historical Forecast API.** La Historical Forecast API cose las primeras
   horas de cada pasada, así que su valor para el día D se emitió durante el propio D: usarla como entrada
   sería fuga. La Previous Runs API es el archivo de previsiones de Open-Meteo con antelación conocida. El
   coste es que la meteo tiene 48-72 h de antelación; un operador real tendría la pasada de las 00Z de D-1,
   un día más fresca. La Single Runs API, que permitiría elegir esa pasada, no conserva pasadas antiguas.
2. **Hasta dónde llega el archivo de previsiones.** GFS a 48 h: temperatura desde 2021-04, con un hueco del
   2023-12-30 al 2024-01-20; el resto de variables solo desde 2024-01-20. ECMWF, ICON y ARPEGE desde
   2024-02. JMA es el único con temperatura a 48 h desde 2016, y es lo que uso antes de 2021-04 y en el
   hueco. Radiación y nubosidad antes de 2024 quedan como dato ausente. No se ha rellenado con reanálisis.
3. **Reentreno mensual en walk-forward** en vez de un único entrenamiento hasta 2024-12-31. El encargo pide
   walk-forward; lo aplico por igual al baseline.
4. **Historia de entrenamiento 2016-2018 de otra fuente de REE.** El widget `demanda-tiempo-real` de apidatos
   devuelve 502 antes de 2019. Para entrenar (nunca para puntuar) uso el servicio público sin token que hay
   detrás de demanda.ree.es. Esa serie va un 5,4 % por debajo de la de apidatos, de forma estable; la
   reescalo con el cociente por hora del día estimado en el solape de enero-marzo de 2019. Aporta poco
   (375 → 372 MW en validación). El baseline recibe la misma historia.

## Sobre la Prevista de REE

No es una previsión del día siguiente. El 2026-12-12 a las 16:37 la API solo tenía Prevista hasta las 02:55
del día 13, actualizada cinco minutos antes. Es una previsión a unas horas vista que se refresca de forma
continua. Sus 257 MW de test son una referencia de lo que se consigue con horizonte corto, no un rival.

## Intentos

53 filas en `experiments.tsv` (idea, MAE y MAPE de validación, decisión). Resumen del camino:

| Paso | MAE val (MW) |
|---|---|
| LightGBM solo con retardos | 948,6 |
| + objetivo relativo, festivos nacionales y autonómicos | 818,6 |
| + madrugada de D-1 | 779,2 |
| + temperatura (Madrid 645,6; ponderada por población 641,2; multimodelo 649,7) | 641,2 |
| + grados-día, ciudades, radiación, nubosidad, humedad, viento | 553,9 |
| + retardos por hora local, pérdida L2, último domingo/sábado | 521,5 |
| + historia desde 2019 | 489,6 |
| + muestras 09:00-09:35, bloques, modelos meteo como diferencias | ~482 |
| Corrección de sesgo con los errores propios pasados | 476,6 |
| **Ridge por hora** (cambio radical de modelo) | 414,0 |
| + olvido exponencial, alpha menor | 406,9 |
| + bisagras de temperatura y pesos de los retardos por día de la semana | 390,2 |
| + cruces retardo × grados-día y delta de temperatura × laborable | 375,2 |
| + historia 2016-2018 | 372,2 |
| **Mezcla final 80/10/10** | **368,2** |

Descartados: pesos por recencia en GBM (584,1), entrenar solo desde 2024 (729,4), pérdida L1 con historia
larga (501,7), excluir el confinamiento (490,2), tendencia temporal (484,3), GBM sobre los residuos de la
ridge (405,2), corrección de sesgo sobre la ridge (384,8), tercera capa de cruces (375,4).

Un diagnóstico útil: sustituir la previsión meteo de 48 h por meteo "tipo observación" del propio día D (con
fuga, solo como prueba) no mejora nada (491 frente a 493 MW con GBM). La antelación de la meteo no es el
cuello de botella con estas features.

## Lo que no pude hacer o comprobar

- **El −50 % en test.** Queda en −43,8 %. Para seguir iterando con garantías haría falta un periodo de test
  nuevo que nadie haya mirado, o aceptar que el test actual pasa a ser validación.
- **La semántica exacta de `previous_day2`.** Asumo que es la previsión disponible al menos 48 h antes de la
  hora de validez, que es lo que dice la documentación de Open-Meteo. No he podido verificarlo contra
  pasadas concretas.
- **La latencia de publicación de REE** la medí una sola vez, hoy. No sé si era la misma en 2025.
- **El origen del 5,4 %** entre la serie antigua de REE y la de apidatos. Solo afecta a datos de
  entrenamiento de 2016-2018.
- **Festivos locales** (San Isidro, La Mercè): la librería `holidays` solo da los autonómicos.
- `--fresh` no recalcula los miembros de una mezcla; para eso hay que borrar `data/preds/<miembro>/`.
