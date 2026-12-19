# Prerregistro: precio del mercado diario de OMIE a 7 días

Escrito el 2026-12-18. Se confirma en git antes de la primera emisión a la que se aplica, el domingo
**2026-12-20 a las 09:30** (Europe/Madrid). Si el commit llega después, la cuenta empieza el domingo siguiente y
se dice en el commit. Ningún PREREG anterior cambia: este es un experimento nuevo y separado del previsor de
demanda (`gridfc/`, `gridfc_intraday/`), que no se toca.

## Qué se predice

- **Emisión:** cada domingo a las 09:30 Europe/Madrid, antes de la subasta diaria de las 12:00.
- **Objetivo:** el precio horario de España del mercado diario de OMIE, de lunes a domingo de la semana siguiente
  (antelación 1 a 7 días). Desde el 2025-10-01 el precio horario es la media de los cuatro cuartos de hora. Los
  días de 23 y 25 horas tienen 23 y 25 filas.
- **Salida:** `live/omie/AAAA-MM-DD.csv` (fecha del domingo de emisión) en la rama `live/omie`, con la previsión
  horaria, la banda del 80 %, la probabilidad de "día barato" de lunes a viernes y el día elegido. Junto a ella,
  `AAAA-MM-DD.inputs.json` con los hashes de cada dato de entrada tal como se descargó.
- **Prueba de fecha:** la fecha del commit en git debe ser anterior a las 12:00 del domingo de emisión. Un fichero
  emitido no se sobrescribe ni se borra. Una emisión que falta, falta: no se rellena después.

## Datos (vintage)

Cada dato se usa tal como existía a las 09:30 del domingo:

- precios de OMIE hasta el propio domingo (su subasta fue el sábado);
- futuro semanal base de OMIP: la última liquidación de una sesión estrictamente anterior al día de emisión;
- meteorología: previsión, nunca la observada. Para la antelación k se usa la pasada de Open-Meteo
  `previous_day{k+1}` (de la víspera de la emisión, ya publicada a las 09:30), la misma que en el backtest; la de
  7 días repite la de 6, marcada. La previsión fresca del domingo se descarga y se archiva, y solo rellena huecos
  de la anterior; el fichero de entradas cuenta cuántos.
- ESIOS 460 no guarda versiones pasadas: no entra en el modelo. Se archivará cuando haya token en la máquina de
  emisión.

## Previsor

El previsor que se prerregistra es una **combinación** (`omie/combo.py`) de tres previsiones emitidas el mismo
domingo:

- **nuestro modelo** (`omie/model.py`, `omie/backtest.py`): ridge por (antelación, hora) sobre ventanas de 8
  semanas, 12 semanas, 3 años y 4 años, con pesos, alpha y asinh elegidos solo con emisiones anteriores, y la
  media semanal ajustada hacia una ridge semanal sobre OMIP y medias pasadas. El X-model de curvas de OMIE
  (`omie/xmodel.py`) queda dentro de la selección anidada; en el backtest no se eligió ninguna semana;
- **LEAR** y **DNN**, los mismos que se usan como rivales (abajo).

En cada emisión, los pesos (positivos, suman 1) minimizan el MAE horario de todas las emisiones anteriores; con
menos de 8, son iguales. La combinación se desplaza para que su media semanal sea la de nuestro modelo. La banda
del 80 % es ACI por antelación sobre los errores pasados de la propia combinación. `p_cheap` y `pick` salen de la
combinación.

**Elegida después de ver el backtest.** Nuestro modelo solo no alcanzaba la meta 1 (9,0 % frente al 10 %); la
combinación se probó después y la alcanza por 0,03 €/MWh. Esa elección infla la cifra del backtest; por eso la
prueba que cuenta es la de este fichero, en semanas que nadie ha visto. Nuestro modelo solo se puntúa aparte como
referencia, sin regla. La combinación usa a LEAR y DNN como entradas: gana un previsor que se apoya en ellos, no
uno que prescinde de ellos.

El código es el del commit que confirma este fichero en `omie/`, sin cambios durante la prueba.

## Rivales

- **LEAR** y **DNN** de epftoolbox (`omie/rivals/`, commit 47d6e06), extendidos a 7 días con nuestras mismas
  variables, reajustados en cada emisión con las configuraciones y los ensayos de DNN ya elegidos. Nuestro LEAR
  reproduce las cifras publicadas con un margen del 2,25 % en el ensemble (las ventanas de 3 y 4 años, dentro del
  2 %); se compite contra él tal cual.
- **OMIP:** la liquidación del contrato semanal base, en bruto y corregida por su prima media pasada.
- **Ingenuo:** copiar el precio de 7 días antes (denominador del rMAE).

## Meta (no se rebaja)

Sobre las semanas emitidas en vivo:

1. MAE horario al menos un **10 % menor** que el mejor de LEAR y DNN, con **Diebold-Mariano p < 0,05** sobre las
   diferencias semanales (Newey-West, 4 semanas, corrección HLN), frente a los dos.
2. Media semanal con menor error absoluto que OMIP **en bruto y corregido** a la vez.
3. Al menos el **40 %** del ahorro posible al elegir el día más barato de lunes a viernes.

Secundario, sin regla: cobertura de la banda del 80 % (objetivo 75–85 %) y anchura media; valor económico
relativo de la probabilidad de "día barato" (precio medio al menos un 15 % inferior a la media de lunes a viernes)
según la relación coste/pérdida; rMAE por antelación.

## Puntuación

- Cada sábado a las 14:00, cuando ya se conocen los siete días de la última semana emitida, se escribe
  `live/omie/SCORE.md` en la rama `live/omie` (`uv run python -m omie.live score`).
- Con menos de **12 semanas** puntuadas, el resultado se llama **"no concluyente"**, pase o no pase la meta.
- Se informa siempre la cifra, pase o no. Si no se alcanza, se dice qué pieza falla.

## Expectativa declarada de antemano

Backtest anidado walk-forward, 101 emisiones (2025-01-05 a 2026-12-06), 16.968 horas:

| | MAE €/MWh | rMAE |
|---|---|---|
| Combinación (prerregistrada) | 20,88 | 0,675 |
| Nuestro modelo solo | 21,13 | 0,683 |
| DNN | 23,23 | 0,751 |
| LEAR | 23,37 | 0,755 |
| Copiar 7 días antes | 30,95 | 1,000 |

- Meta 1: pasa por muy poco: 20,88 frente a ≤ 20,91 (10,1 % mejor que la DNN); DM p = 0,002 frente a LEAR y
  0,001 frente a DNN. Nuestro modelo solo: 21,13 (9,0 %), no pasa.
- Meta 2: pasa por muy poco (8,88 frente a 8,91 en bruto y 8,97 corregido; p = 0,89 y 0,75).
- Meta 3: pasa (56,3 % del ahorro posible de lunes a viernes; nuestro modelo solo, 52,7 %).
- Banda de la combinación: cobertura 80,0 % (78–81 % por antelación y por trimestre), anchura media 72,1 €/MWh.
- OMIP tuvo volumen negociado en mercado en 1 de las 101 semanas (OTC en 2, interés abierto en 7).
