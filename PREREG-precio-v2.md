# Prerregistro: retador v2 del precio de OMIE a 7 días

Escrito el 2026-12-19. Se confirma en git antes de la primera emisión a la que se aplica, el domingo
**2026-12-20 a las 09:30** (Europe/Madrid), junto al previsor de `PREREG-precio.md`. Si el commit llega después,
la cuenta empieza el domingo siguiente y se dice en el commit.

**`PREREG-precio.md` no cambia y sigue siendo la prueba oficial.** Su combinación se emite y se puntúa igual,
con el mismo código: con las opciones por defecto, `omie/model.py` da exactamente el mismo resultado que antes
(lo comprueba `tests/test_omie_v2.py`). Este fichero añade un retador que se emite en las mismas filas, en
columnas aparte, y se puntúa por separado.

## Qué cambia respecto a PREREG-precio

Emisión, objetivo, datos (vintage), rivales, meta y regla de las 12 semanas son los de `PREREG-precio.md`. Solo
cambia el previsor:

1. **Nuestro modelo v2 (`ours_v2`).** En PREREG-precio, la ridge en bruto predice el precio menos 1 × OMIP en
   todas las horas, lo que obliga a que OMIP mueva igual la madrugada, el mediodía solar y el pico de la tarde.
   En v2 ese desplazamiento es 0 (`raw_offset_weight=0`): OMIP sigue como variable y la ridge aprende su peso en
   cada hora. La variante asinh se calcula sobre el precio menos OMIP (`asinh_anchor=True`); en PREREG-precio no
   estaba anclada y no se elegía nunca. Todo lo demás (ventanas, selección anidada, ajuste semanal, bandas) es
   igual.
2. **Combinación v2 (`combo_v2`).** La misma combinación de `omie/combo.py` (pesos positivos que suman 1 por MAE
   de emisiones anteriores, media semanal de nuestro modelo, banda ACI), con `ours_v2` en lugar de `ours`, más
   LEAR y DNN.
3. **Corrección horaria de sesgo.** Para cada emisión: el error medio por hora local de la combinación en las
   **8 emisiones anteriores** (solo precios conocidos antes de la emisión), por **0,5**, menos su media sobre las
   horas de la semana. Se resta a la previsión y a la banda. Como la corrección suma cero, la media semanal (y la
   comparación con OMIP) no se mueve.

`p_cheap` no se emite para v2; `pick_v2` es el día de lunes a viernes con menor media prevista por `combo_v2`.

Columnas en `live/omie/AAAA-MM-DD.csv`: `combo_v2`, `combo_v2_lo80`, `combo_v2_hi80`, `ours_v2`, `pick_v2`. Si v2
falla en una emisión, esas columnas quedan vacías, el error queda en `AAAA-MM-DD.inputs.json` y la emisión de
PREREG-precio sale igual.

El código es el del commit que confirma este fichero en `omie/` (`omie/v2.py` y las opciones de
`omie/model.py`), sin cambios durante la prueba.

## Elegido después de ver el backtest

Las tres piezas se eligieron mirando el mismo backtest de 101 emisiones con el que se compara: se probaron
desplazamientos de 1, 0,5, 0,25 y 0 y un desplazamiento distinto por hora; meteorología observada en el
entrenamiento (descartada por vintage); curva de potencia eólica; asinh anclada sola y promediada; X-model en la
combinación; y la corrección horaria con y sin media cero. Se quedó la mejor. Las cifras de abajo son, por tanto,
optimistas. Solo cuentan las semanas en vivo.

## Meta y puntuación

La misma meta de `PREREG-precio.md`, sin rebajar, con `combo_v2` como candidato:

1. MAE horario al menos un **10 % menor** que el mejor de LEAR y DNN, con **Diebold-Mariano p < 0,05** sobre las
   diferencias semanales frente a los dos.
2. Media semanal con menor error absoluto que OMIP **en bruto y corregido** a la vez.
3. Al menos el **40 %** del ahorro posible al elegir el día más barato de lunes a viernes.

- Se puntúa en `live/omie/SCORE.md`, sección "Retador v2", el mismo sábado a las 14:00, solo sobre las semanas en
  que `combo_v2` se emitió completo, frente a LEAR, DNN y OMIP de esas mismas semanas. Las semanas sin v2 se
  cuentan y se listan.
- Con menos de **12 semanas** puntuadas con v2, el resultado se llama **"no concluyente"**, pase o no pase.
- Que v2 pase no cambia el resultado de PREREG-precio, ni al revés. Si v2 pasa y PREREG-precio no, se dice así,
  con esta nota de que v2 se eligió más tarde.

## Expectativa declarada de antemano

Mismo backtest anidado walk-forward, 101 emisiones (2025-01-05 a 2026-12-06), 16.968 horas:

| | MAE €/MWh | rMAE |
|---|---|---|
| Combinación v2 (este retador) | 20,39 | 0,659 |
| Nuestro modelo v2 solo | 20,77 | 0,671 |
| Combinación de PREREG-precio | 20,88 | 0,675 |
| Nuestro modelo de PREREG-precio | 21,13 | 0,683 |
| DNN | 23,23 | 0,751 |
| LEAR | 23,37 | 0,755 |
| Copiar 7 días antes | 30,95 | 1,000 |

- Meta 1: pasa, 20,39 frente a ≤ 20,91 (12,2 % mejor que la DNN); DM p = 0,0004 frente a LEAR y 0,00004 frente a
  DNN.
- Meta 2: pasa por muy poco, como PREREG-precio (diferencia −0,04 €/MWh en bruto y −0,09 corregido; p = 0,89 y
  0,75). La media semanal sale del mismo ajuste hacia OMIP: es un empate estadístico y es la pieza con más riesgo.
- Meta 3: pasa (59,1 % del ahorro posible de lunes a viernes).
- Banda: cobertura 80,2 %, anchura media 70,8 €/MWh.
