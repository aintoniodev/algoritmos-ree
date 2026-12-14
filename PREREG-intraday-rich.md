# Prerregistro de la prueba intradía del modelo rich

Escrito el 2026-12-14 y confirmado en git antes de la primera emisión que cuenta. No se edita. Si hay que
cambiar algo, se escribe un fichero nuevo, la cuenta empieza de cero y se dice. Corre en paralelo a
`PREREG-intraday.md` sin tocarla: el modelo core, su código (`core.py`), sus coeficientes
(`intraday_coef.json`) y su rama `live/intraday` siguen igual. No toca `gridfc/`.

## Qué se prueba

Que el modelo rich (`gridfc_intraday/rich.py`, `research/intraday-rich.md`) se equivoca menos que el modelo core
en la hora siguiente, sobre las mismas emisiones.

## Previsor

`gridfc_intraday.rich`, con el código del commit que contiene este fichero y el modelo congelado en
`intraday_rich.json`: ridge por (hora local, horizonte) sobre la lista de variables "rich", vida media de 730
días, alpha 10 en h = 1, 30 en h = 2-3 y 100 en h = 4-6. Ajustado con las horas de emisión hasta el
2026-11-30. No se reajusta durante la prueba.

- **Emisión**: cada hora a las HH:50 Europe/Madrid, con su propio temporizador (`gridfc-intraday-rich`).
- **Datos que usa**: las muestras de 5 minutos del Real de apidatos selladas hasta las HH:35 de los últimos 9
  días; la base de gridfc tal como se emitió (`live/D.csv`) hasta la hora H+6. Lo posterior se descarta.
  Una variable que no se puede calcular (falta un dato) toma la media del entrenamiento, igual que en el
  backtest.
- **Previsiones**: las mismas 6 horas que core (h = 1 a 6).

## Rivales

1. **core**: la emisión de `live/intraday` con la misma hora de emisión.
2. **REE Prevista a la hora de emisión**, guardada en el mismo fichero, como en `PREREG-intraday.md`.

## Prueba de fecha

Cada emisión es un fichero `AAAA-MM-DD/HHMM.csv` en la rama `live/intraday-rich` de `origin`, con un commit y
un push por emisión. Cuenta como **a tiempo** si la fecha del commit que añadió el fichero es anterior a las
HH+1:00. Una emisión no se sobrescribe nunca.

## Métrica, periodo y regla

- **Métrica**: MAE horario en MW contra la media horaria del Real de apidatos (12 muestras), sobre las horas
  con emisión a tiempo de rich y de core, Prevista a la hora de emisión y dato real (emparejado).
- **Periodo**: emisiones con hora de emisión entre el **2026-12-22 00:00 y el 2027-01-20 23:59** (30 días). Es
  la primera hora en la que los retardos de una semana salen todos de `live/D.csv` emitidos de verdad (el
  primero es el del 2026-12-14). Lo anterior es ensayo y no cuenta.
- **Regla primaria, h = 1, rich frente a core**: rich gana si su MAE es menor y Diebold-Mariano sobre la
  diferencia diaria de error absoluto (Newey-West con 7 días, corrección de Harvey-Leybourne-Newbold,
  bilateral) da p < 0,05. MAE menor con p ≥ 0,05: "no concluyente". MAE mayor: pierde.
- **Secundario**, con la misma regla y sin corrección por comparaciones múltiples: h = 2 a 6 frente a core, y
  h = 1 y 2 frente a la Prevista de REE a la hora de emisión.
- Se calcula con `uv run python -m gridfc_intraday.live --model rich --score`.

## Expectativa declarada de antemano

Backtest anidado (`research/intraday-rich.md`), MAE en MW:

| | h = 1 | h = 2 | h = 6 |
|---|---|---|---|
| core, 2022-04 a 2026-11 | 165,7 | 236,3 | 339,8 |
| rich anidado, 2022-04 a 2026-11 | 152,0 | 221,9 | 325,1 |
| core, 2024-01 a 2026-11 | 179,3 | 255,8 | 359,5 |
| rich con ajustes fijados en 2022-23, 2024-01 a 2026-11 | 162,5 | 238,8 | 340,5 |

Rich menos core en h = 1: −13,8 MW [−15,3, −12,3], p = 9e-57. Espero que rich gane en h = 1 frente a core por
unos 10-17 MW. Con 30 días la diferencia diaria puede no bastar para p < 0,05 si el invierno se porta distinto
del backtest; en ese caso el resultado es "no concluyente" y se dice así.

Límite conocido: la lista de variables la escribió un agente después de ver 2022-2026. Los ajustes se eligieron
sin ver los meses puntuados, la lista no. Esta prueba en vivo es la que no tiene ese problema.
