# Prerregistro: retador v3 del precio de OMIE a 7 días

Escrito el 2026-12-21. Se confirma en git antes de la primera emisión a la que se aplica, el domingo **2026-12-27**
(Europe/Madrid). Si el commit llega después, la cuenta empieza el domingo siguiente.

**`PREREG-precio.md` y `PREREG-precio-v2.md` no cambian.** Su código (`omie/`) no se toca. v3 vive en `omie_v3/`, se
emite en otra rama y se puntúa aparte. Emisión, objetivo, datos (vintage), rivales, meta y regla de las 12 semanas
son los de `PREREG-precio.md`.

## Previsor

**`ours_v3`** (`omie_v3/v3.py`):

1. **Tiempo de los días pasados.** Cada precio pasado (0, 1, 2, 6, 7, 13 y 20 días) va con el viento, sol, nubes y
   temperatura medios de su día. v1 y v2 solo ven el tiempo de los días que predicen.
2. **Seis ridges** por (antelación, hora) con memoria exponencial (semivida de 120, 200 y 400 días), desplazamiento
   de 0 y 0,5 × OMIP y alpha 100, a partes iguales.
3. **Árboles** (LightGBM, pérdida absoluta, 12 semillas) sobre precios relativos a su nivel. Pesan la mitad; las
   ridges, la otra mitad.
4. **Nivel semanal:** ridge de la media a 7 días sobre OMIP, precios pasados y tiempo previsto y pasado. La media
   de la previsión se mueve a medio camino hacia él.

**`combo_v3`, el candidato que se puntúa:** la combinación de `omie/combo.py` con `ours_v3`, LEAR y DNN, su banda ACI
y la corrección horaria de sesgo de v2. `pick_v3` es el día de lunes a viernes con menor media prevista.

## Emisión

Después de la emisión de PREREG-precio y antes de las 12:00 del domingo, con los mismos datos archivados. Ficheros
`live/omie_v3/AAAA-MM-DD.csv` y `.inputs.json` en la rama `live/omie-v3`. No se sobrescriben ni se rellenan después.
El código es el del commit que confirma este fichero en `omie_v3/`, sin cambios durante la prueba; cada emisión
guarda sus hashes.

## Cómo se eligió

- Todo se eligió con las 52 emisiones de 2024, y la receta se confirmó en git (`f7f53ad`, `4a31d58`) antes de
  calcular 2025-26. En 2024: 16,54 €/MWh frente a 19,98 de nuestro modelo v1.
- 2025-26 se calculó dos veces. La primera (3 semillas) dio 19,70. Al repetir una emisión se vio que cada ejecución
  daba un resultado distinto, porque el orden de las variables era aleatorio. Se fijó el orden y se subió a 12
  semillas para promediar el ruido, confirmado en git (`40ca4b0`) antes de ver su efecto. **Nada más cambió.** No es un periodo virgen: ya se había usado para
  elegir v1 y v2, y de ahí vienen la combinación y la corrección de sesgo.
- Después se miraron otros dos niveles semanales (el de v1 y la media de ambos). Con el de v1 pasaría la meta 2 por
  0,04 €/MWh, con más error horario (19,76 frente a 19,70 entonces). No se adoptó: habría sido elegir con el examen abierto.
- Se probaron y descartaron gas, CO₂, precio francés y generación real: no mejoraban 2024.

## Meta y puntuación

La de `PREREG-precio.md`, sin rebajar, con `combo_v3` como candidato: (1) MAE un 10 % menor que el mejor de LEAR y
DNN con Diebold-Mariano p < 0,05 frente a los dos; (2) media semanal mejor que OMIP en bruto y corregido; (3) al menos
el 40 % del ahorro de lunes a viernes.

Se puntúa los sábados en `live/omie_v3/SCORE.md`, junto a v1 y v2 en las mismas semanas. Las semanas de v1 sin v3 se
listan. Con menos de **12 semanas**, "no concluyente". Con tres previsores en prueba, que uno pase es más fácil por
azar: se informa siempre de los tres.

## Expectativa declarada de antemano

101 emisiones (2025-01-05 a 2026-12-06):

| | MAE €/MWh | Error de la media semanal |
|---|---|---|
| **Combinación v3** | **19,59** | 9,50 |
| `ours_v3` solo | 19,80 | 9,50 |
| Combinación v2 | 20,39 | 8,88 |
| Combinación v1 | 20,88 | 8,88 |
| DNN | 23,23 | 12,40 |
| LEAR | 23,37 | 11,25 |

- Meta 1: **pasa**, 15,7 % mejor que la DNN; DM p = 0,00003 frente a LEAR y 0,000000004 frente a DNN. Mejora a v2 en
  65 de 101 semanas (−0,80 €/MWh de media, t = −3,4).
- Meta 2: **no pasa**. Su media semanal falla 0,58 €/MWh más que OMIP en bruto y 0,52 más que corregido (p = 0,27 y
  0,33). En 2024 sí ganaba a OMIP. Es su punto débil conocido: **lo esperable es que v3 no cumpla la meta completa**.
- Meta 3: **pasa**, 61,3 % del ahorro posible.
- Banda del 80 %: cobertura 80,2 %, anchura media 69,2 €/MWh.
- No arregla fallos como el del lunes 2026-12-21: habría previsto 100 €/MWh frente a 145,8 reales (v1, 89,5).
