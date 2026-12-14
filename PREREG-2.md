# Prerregistro 2: la prueba prospectiva contra la previsión D+1 oficial de REE

Escrito el 2026-12-14, antes de las 09:50, y confirmado en git antes de la primera emisión a la que se
aplica. `PREREG.md` no se edita. Este fichero dice qué cambia y por qué, como exige su primer párrafo.

## Qué ha cambiado y qué consecuencia tiene

El 2026-12-14 conseguí el token de ESIOS y cambié `gridfc/`:

- Nuevo `gridfc/esios.py`.
- `gridfc/live.py` guarda una instantánea de ESIOS después de emitir y puntúa contra ella.
- `gridfc/eval.py`: `nested_report` acepta qué columnas mostrar.

Ningún cambio toca el camino que produce la previsión: `issue`, `gridfc.nested`, `gridfc.zoo` y los datos de
entrada son los mismos. Aun así, `PREREG.md` dice que si se cambia `gridfc/` la prueba es distinta. Por eso:

- **La cuenta de días empieza de cero** con la previsión del **2026-12-15** (emitida el 2026-12-14 a las 09:50).
- La previsión del 2026-12-14, emitida el 13 con el commit `48e1d1a`, se puntúa y se informa aparte. No se suma.
- Todo lo demás de `PREREG.md` sigue igual: emisión, prueba de fecha por commit, métrica, 30 días puntuables,
  meta de 240 MW, comparación con la Prevista y con OpenSTEF, bootstrap y Diebold-Mariano.

## Rival nuevo: la previsión D+1 oficial de REE

`PREREG.md` comparaba con la Prevista de apidatos, que REE rehace a horas vista. ESIOS publica la previsión
D+1 de REE: el indicador **1775, "Previsión diaria D+1 demanda"**, horaria.

- **Valor que cuenta**: el de la última instantánea de 1775 tomada antes de las 00:00 Europe/Madrid del día D.
  Las instantáneas las toma `gridfc.esios snap` cada 15 minutos en `data/esios/snaps/`. El 2026-12-14 a las
  08:09 la 1775 del día 15 aún no existía, así que REE la publica después de nuestra hora de corte. Esto le
  da más información que a gridfc, nunca menos.
- Si falta la instantánea, se usa lo que devuelve ESIOS al puntuar, y `--score` lo dice por su fecha.
- **Escala**: ESIOS mide la demanda un 6 % más baja que apidatos (razón 0,94, desviación 0,004). La 1775 se
  puntúa contra el real de ESIOS (indicador 1293) y su error relativo se pasa a MW de nuestra escala:
  |f − r| / r · y, donde y es el Real de apidatos. gridfc se puntúa contra y, como siempre.
- **Regla**, la misma de `PREREG.md`, sobre los mismos 30 días puntuables y en las mismas horas:
  - gridfc gana a la D+1 de REE si su MAE es menor y Diebold-Mariano da p < 0,05.
  - Si el MAE es menor pero p ≥ 0,05, el resultado es "no concluyente".
  - Si el MAE es mayor, pierde.
- **Sesgo de la conversión, declarado**: puntuando la misma previsión en las dos escalas, ESIOS la empeora
  7,4 MW de media (215,6 frente a 208,1 MW, 2021-2026). En el backtest, la 1775 sale a 421,8 MW tal cual y a
  407,4 MW corregida hora a hora. Se informa de las dos cifras. **La regla se aplica a la corregida**, que es la
  más favorable a REE, con el factor por hora local calculado en el backtest 2021-04 a 2026-11.
- También se informa, sin regla, de la 460 tal como estaba en ESIOS a nuestra hora de emisión
  (`live/esios/D.csv`, que se sube en el mismo commit que la previsión).

## Expectativa declarada de antemano

En el backtest anidado (2021-04 a 2026-11), gridfc saca 397,0 MW y la 1775 corregida 407,4 MW:
−10,4 [−23,4; +2,3], p = 0,11. En 2026, 439 frente a 445 MW. Lo esperable con 30 días es un
**no concluyente**. Una victoria con p < 0,05 en 30 días sería una sorpresa.
