# Prerregistro de la prueba intradía de gridfc

Escrito el 2026-12-14 y confirmado en git antes de la primera emisión que cuenta. No se edita. Si hay que
cambiar algo, se escribe un fichero nuevo, la cuenta empieza de cero y se dice. Es independiente de `PREREG.md`
y `PREREG-2.md`: no toca `gridfc/` ni la prueba de la víspera.

## Qué se prueba

Que corregir cada hora la previsión de la víspera de gridfc con la demanda que ya se ha medido se equivoca menos,
en la hora siguiente, que la Prevista de REE tal como REE la muestra en ese mismo momento.

## Previsor

`gridfc_intraday`, con el código del commit que contiene este fichero y los coeficientes congelados en
`intraday_coef.json`. Se ajustaron con los 365 días anteriores al 2026-12-01 y no se reajustan durante la prueba.

- **Emisión**: cada hora a las HH:50 Europe/Madrid, con un temporizador local.
- **Datos que usa**: las muestras de 5 minutos del Real de apidatos sellados hasta las HH:35. Se descarta todo
  lo posterior aunque ya esté publicado, igual que en el backtest.
- **Base**: la previsión de la víspera de gridfc tal como se emitió (`grid-forecast/live/D.csv`). Si falta para
  una hora, esa hora no tiene previsión y no se puntúa.
- **Previsiones**: la media horaria de las 6 horas que empiezan a las HH+1:00, ..., HH+6:00 (h = 1 a 6).

## Rival

**REE Prevista a la hora de emisión**: la media horaria de las muestras de 5 minutos de la Prevista que devuelve
apidatos en la misma ejecución, para las mismas horas. Se guarda en el mismo fichero que nuestra previsión. La
Prevista final (lo que apidatos devuelve al puntuar) se informa como referencia, sin regla.

## Prueba de fecha

Cada emisión es un fichero `AAAA-MM-DD/HHMM.csv` en la rama `live/intraday` de `origin`, con un commit y un push
por emisión. Cuenta como **a tiempo** si la fecha del commit que añadió el fichero es anterior al inicio de la
hora h = 1 (las HH+1:00). Una emisión no se sobrescribe nunca. Una hora sin emisión se pierde.

## Métrica, periodo y regla

- **Métrica**: MAE horario en MW contra la media horaria del Real de apidatos (12 muestras), sobre las horas en
  las que existen nuestra previsión, la Prevista a la hora de emisión y el dato real.
- **Periodo**: las emisiones a tiempo con hora de emisión entre el 2026-12-15 00:00 y el 2027-01-13 23:59
  (30 días, unas 720 emisiones). Las de antes del día 15 son ensayo y no cuentan.
- **Regla primaria, h = 1**: gridfc intradía gana si su MAE es menor y Diebold-Mariano sobre la diferencia
  diaria de error absoluto (Newey-West con 7 días, corrección de Harvey-Leybourne-Newbold, bilateral) da
  p < 0,05. Si el MAE es menor pero p ≥ 0,05, el resultado es "no concluyente". Si es mayor, pierde.
- **Secundario**: h = 2 a 6 con la misma regla, sin corrección por comparaciones múltiples, y frente a la
  previsión de la víspera.
- Se calcula con `uv run python -m gridfc_intraday.live --score`.

## Expectativa declarada de antemano

Backtest 2022-04 a 2026-11 (`uv run python -m gridfc_intraday.backtest`), 40.416 horas, contra la Prevista
**final**, que es el mejor caso para REE:

| h | gridfc intradía | REE Prevista final |
|---|---|---|
| 1 | 165,7 MW | 226,2 MW |
| 2 | 236,3 MW | 226,2 MW |
| 3 | 278,9 MW | 226,2 MW |
| 6 | 339,8 MW | 226,3 MW |

La Prevista final saca lo mismo a cualquier h porque es el mismo valor guardado para las mismas horas. Eso no
dice con cuánta antelación lo calculó REE. Corregido el 2026-12-14, antes de la primera emisión que cuenta: la
versión anterior de este párrafo deducía de ahí que REE la rehace poco antes de cada hora, y no se sigue.

Lo esperable: **gana gridfc en h = 1**, con una duda declarada. Si la Prevista que muestra REE diez minutos antes
de la hora ya es su valor final, la ventaja del backtest debería mantenerse. Si REE la sigue rehaciendo dentro de
la propia hora, en vivo jugará con más información que nosotros. En h ≥ 2 no hay base para predecir nada.
