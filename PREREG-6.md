# Prerregistro 6: siete columnas de calendario en dos miembros de la víspera

Escrito el 2026-12-22. Se confirma en git, en `main`, antes de la primera emisión a la que se aplica.
`PREREG.md`, `PREREG-2.md`, `PREREG-3.md`, `PREREG-4.md`, `PREREG-5.md`, `PREREG-intraday.md` y
`PREREG-intraday-rich.md` no se editan. Este fichero dice qué cambia y por qué, como exigen.

COUNT_FROM: 2026-12-24

## Qué cambia en la víspera

- **Siete columnas más en el diseño de dos miembros** (`gridfc/k2.py`), con un coeficiente por hora del día. Los dos
  miembros son la ridge con filtro de Kalman de `PREREG-5.md` y la bolsa de tres ridges de `PREREG-4.md`:
  - **vuelta de vacaciones** (4): `ret_xmas` (8 a 14 de enero), `ret_easter` (la semana siguiente al Lunes de
    Pascua), `ret_sep` (1 a 7 de septiembre) y `ret_hol7` (el mismo día de la semana anterior fue festivo). Marcan los
    días cuya referencia, D-7, cayó en un periodo de vacaciones;
  - **luz** (2): `twilight` y `dark_sun`, la parte de la población peninsular en crepúsculo y sin sol en cada hora;
  - **fiestas locales** (1): `munhol`, la parte de la población con fiesta local en su municipio, en día laborable que
    no es festivo autonómico, según los listados oficiales de siete comunidades (30,5 de 44,5 millones de personas).
- Los miembros se llaman `k2_kalman` y `k2_ridge`, y ocupan en `POOL` y en los postprocesos el sitio de `r3_kalman` y
  `r3_ridge`. La red, el LightGBM, la selección mensual de pesos, el ancla y los días especiales no cambian. No se ha
  reajustado ningún parámetro.
- Las siete columnas son función de la fecha, de la hora y de listados publicados antes de que empiece el año. No
  añaden ningún dato medido.
- La hora de emisión, los datos medidos de entrada y el formato de `live/AAAA-MM-DD.csv` no cambian. `gridfc_mw` pasa a
  ser la previsión con las siete columnas. `live/series/AAAA-MM-DD.csv` gana `k2_kalman_mw`, el miembro nuevo, y
  `prereg5_mw`, la previsión de `PREREG-5.md` tal como se habría emitido. `r3_kalman_mw` y `prereg4_mw` se siguen
  guardando.

## Los listados de fiestas locales

`gridfc/municipal_holidays.csv` guarda, por fecha y comunidad, los habitantes de los municipios con fiesta local, y en
su cabecera la fuente oficial de cada comunidad y año. Lo genera `tools/municipal_holidays.py`. Cubre las siete
comunidades (Andalucía, Aragón, Asturias, Cataluña, Galicia, Madrid y País Vasco) en todos los años de 2021 a 2027.

- **Si falta el listado de un año**, esa comunidad cuenta como sin fiestas locales ese año, el log de la emisión lo
  avisa y la previsión sale igual. El código de investigación reutilizaba en silencio las fechas del año más cercano,
  lo que es falso para las fiestas movibles.
- **Excepción, solo en el entrenamiento.** Las filas de entrenamiento empiezan en 2016 y los listados en 2019 o 2021,
  según la comunidad. Los años anteriores al primer listado toman las fechas de ese primer listado, igual que en la
  investigación. Con un cero en esos años, los coeficientes, y con ellos el backtest, serían otros.
- Añadir los listados de 2028 cambia un fichero congelado. Con las reglas actuales eso pide un prerregistro nuevo y
  reinicia la cuenta.

## Por qué

Sobre `PREREG-5.md` (su blend de investigación, con postprocesos), MAE en MW, cambio positivo = mejora. La
configuración se declaró antes de puntuarla y es una de las tres declaradas.

| | semanas vistas |
|---|---|
| 2021-04 a 2026-11 | 354,87 → 350,69 (+4,18 [+2,61, +5,85]) |
| 2024-01 a 2026-11 | 359,18 → 354,93 (+4,25 [+1,86, +6,71]) |
| julio a noviembre de 2026 | +0,24 [−5,18, +5,24], no concluyente |
| diciembre | +6,25 [−0,64, +13,19] |

Intervalos al 95 % por bootstrap de bloques semanales. La mejora mayor está del 8 al 14 de enero: unos 31 MW en esas
horas.

**Semanas ocultas**: una consulta, la 1 de las 10 previstas, con respuesta solo de pasa o no pasa (umbral de 2 MW, con
1 MW de ruido añadido). Resultado: **pasa**. No se conoce ni se publica la cifra.

## Límites conocidos, declarados

- **Las variables se eligieron sobre el 93 % de las horas puntuadas.** Son las mismas semanas en las que se buscaron y
  se compararon los conjuntos de columnas. El intervalo no corrige esa elección, así que +4,2 MW es probablemente
  optimista.
- **Las columnas de vuelta de vacaciones no estaban en el primer cribado.** Se construyeron después de ver que la
  ganancia de otra variable, la semana de rebajas de invierno, caía del 9 al 13 de enero.
- El único periodo que no vieron ni el cribado ni el ajuste, julio a noviembre de 2026, ni confirma ni desmiente la
  mejora. No contiene ningún enero, donde más se espera.
- De las cuatro columnas de vuelta, solo `ret_xmas` demuestra por separado que aporta.
- Los listados de fiestas locales no tienen versiones archivadas. El de Cataluña incluye correcciones posteriores y en
  varias comunidades no se ha comprobado la fecha de publicación de cada año. Faltan los municipios que no habían
  comunicado sus fiestas y ocho comunidades peninsulares enteras.

## Qué consecuencia tiene

- **La cuenta de días de la víspera empieza de cero** en la fecha de arriba (`COUNT_FROM` en `gridfc/live.py`), que es el
  primer día previsto que cuenta: se emite el 2026-12-23 a las 09:50, después del commit que junta este fichero en
  `main`.
- El 2026-12-23, que iba a ser el primer día de la cuenta de `PREREG-5.md`, se puntúa y se informa aparte. No se suma.
  Si este fichero está en producción antes de su emisión (2026-12-22, 09:50), ese día sale ya con este código, como
  rodaje, y `prereg5_mw` guarda la previsión de `PREREG-5.md`. La cuenta de `PREREG-5.md` termina sin días.
- Todo lo demás de `PREREG.md`, `PREREG-2.md`, `PREREG-3.md`, `PREREG-4.md` y `PREREG-5.md` para la víspera sigue igual:
  emisión, prueba de fecha por commit, métrica, 30 días puntuables, meta de 240 MW, rivales (Prevista de REE, OpenSTEF y
  la D+1 de REE, indicador 1775, con la escala corregida), bootstrap por semanas, Diebold-Mariano y reglas.
- Secundario, sin regla: `prereg5_mw` sobre los mismos días, para medir en vivo lo que añaden las siete columnas.

## El intradía no cambia

El intradía de la ronda 3 (`gridfc_intraday/`) lee la previsión emitida (`gridfc_mw`) y las series F1 de
`live/series/`, que siguen igual. Corrige la previsión nueva con los modelos ya ajustados. No se toca su código, y
`R3_START` (2027-01-01) sigue donde está. rich tampoco cambia.

## Expectativa declarada de antemano

Backtest anidado con el código de este commit (`uv run python -m gridfc.stack backtest`), semanas vistas, MAE en MW:

| | 2021-04 a 2026-11 | 2024-01 a 2026-11 |
|---|---|---|
| regla de producción, con las siete columnas | 351,1 | 355,4 |
| regla de producción de `PREREG-5.md` (`prereg5_mw`) | 354,5 | 359,1 |

Contra las previsiones guardadas de la investigación, hora a hora, de 2021-04 a 2026-11 (diferencia máxima):

- miembro de Kalman: 0,000 MW;
- bolsa de ridges: 0,15 MW (0,005 de media). Viene de ajustar en precisión simple: el mismo ajuste cambia hasta 0,6 MW
  según el número de hilos de cálculo;
- previsión final, con la red y el GBM de la investigación: 0,04 MW (0,001 de media).

La reconstrucción completa con la caché de producción difiere en 11 MW de media por hora, casi todo por el GBM de esa
caché, ya declarado en `PREREG-4.md` y `PREREG-5.md`.

Lo esperable con 30 días es una mejora de 3 o 4 MW sobre `prereg5_mw`, mayor si la cuenta incluye del 8 al 14 de enero.
Es menos que el ruido de 30 días, y poco para cambiar el veredicto frente a la D+1 de REE, la Prevista de REE o la meta
de 240 MW. La prueba se hace igual.

## Límites operativos, declarados

- Cada emisión calcula también la previsión de `PREREG-5.md`, para compararlas. Medido en la misma máquina, la emisión
  pasa de 75-91 s a unos 2 minutos y medio. Empieza a las 09:50, así que termina hacia las 09:53. Con la máquina
  saturada (carga de 40 en 12 núcleos y prioridad mínima) llegó a tardar 8 minutos y medio, frente a 5 y medio.
- Antes de la primera emisión hay que calcular una vez el histórico de los miembros nuevos
  (`uv run python -m gridfc.stack backtest`, unos 13 minutos). No se debe dejar para la preparación de las 09:25, que
  tiene un límite de 20 minutos.
- El miembro de Kalman emitido puede diferir unas décimas de MW del backtest por la escala de la referencia nocturna,
  como dice `PREREG-5.md`. Cuenta la emisión en vivo.
