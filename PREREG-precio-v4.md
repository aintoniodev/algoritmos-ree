# Prerregistro: retador v4 del precio de OMIE a 7 días

Escrito el 2026-12-23. Se confirma en git antes de la primera emisión a la que se aplica, el domingo **2026-12-27**
(Europe/Madrid). Si el commit llega después, la cuenta empieza el domingo siguiente.

**`PREREG-precio.md`, `PREREG-precio-v2.md` y `PREREG-precio-v3.md` no cambian**, ni su código (`omie/`, `omie_v3/`).
v4 vive en `omie_v4/`, se emite en otra rama y se puntúa aparte. Emisión, objetivo, rivales, meta y regla de las 12
semanas son los de `PREREG-precio.md`.

## Previsor

**`ours_v4`** (`omie_v4/v4.py`) es `ours_v3` con 30 variables más. Ridges, árboles (12 semillas), pesos y nivel semanal
no cambian. Las variables nuevas salen de tres pasos:

1. **Varios modelos del tiempo** en 9 puntos de España: GFS, ECMWF, ICON y GEM a la antelación exacta de cada día, y la
   pasada completa del ECMWF de las 12 UTC del día anterior a la emisión, que llega al día 7. De ECMWF, ICON y GEM se
   usa también el viento a la altura de los molinos (100-120 m).
2. **Del tiempo a la generación.** Una ridge por modelo del tiempo y antelación convierte viento y radiación en GW de
   eólica y solar españolas. Se ajusta con pronósticos archivados a esa misma antelación y generación real hasta dos
   días antes de la emisión. Los modelos se promedian con pesos de mínima varianza según sus errores recientes.
3. **Demanda residual.** Se prevé la demanda (calendario, temperatura, demanda reciente) y se le restan eólica y solar.
   El previsor de precio recibe las cuatro series por hora y por día, y las reales de los días 1, 2 y 7 anteriores y
   de los últimos 7 y 28.

**`combo_v4`, el candidato que se puntúa:** la combinación de `omie/combo.py` con `ours_v4`, LEAR y DNN, su banda ACI y
la corrección horaria de sesgo de v2. `pick_v4` es el día de lunes a viernes con menor media prevista.

## Emisión

La última del domingo, después de las de PREREG-precio y v3 y antes de las 12:00. Precios, OMIP, GFS, LEAR y DNN son los
archivados por la primera. ECMWF, ICON y GEM vienen de Open-Meteo y la generación, de energy-charts; cada emisión guarda
su copia y sus hashes. Si falta una fuente, no se emite v4 esa semana: no se rellena después. Ficheros
`live/omie_v4/AAAA-MM-DD.csv` y `.inputs.json` en la rama `live/omie-v4`, que no se sobrescriben. El código es el del
commit que confirma este fichero en `omie_v3/` y `omie_v4/`, sin cambios durante la prueba.

## Cómo se eligió

- El listón se fijó el 2026-12-22, antes de probar nada: MAE de 16,21 €/MWh o menos (un 2 % menos que v3) y t < −2 frente
  a v3 en las 52 emisiones de 2024. Las variantes están en `omie_v4/ladder.csv`. La elegida da **15,68 frente a 16,57**
  (t = −4,1; mejor en 35 de 52 semanas).
- Los dos últimos pasos (pasada completa del ECMWF; viento a la altura de los molinos con pesos de mínima varianza)
  mejoran 2024 en 0,06 y 0,04 €/MWh, dentro del azar. Entraron porque la regla era quedarse con la mejor de 2024.
- También se probaron con 2024 los futuros diarios de OMIP de España y Francia (t = −1,96) y no se adoptaron.
- La receta se confirmó en git (`55588a7`) antes de calcular 2025-26, que se calculó **una sola vez**
  (`omie_v4/result_2025_26.txt`).
- **2025-26 no es un periodo virgen.** Se había usado para v1, v2 y v3. El 22 de diciembre se miraron allí los errores
  de v3 para averiguar su causa (el viento mal previsto), y se comparó el acierto de varios modelos del tiempo en días
  de 2025-26. De ahí salió la idea de v4, aunque no sus ajustes.
- La generación histórica es la publicada hoy, quizá revisada; en vivo se usa la publicada esa mañana.

## Meta y puntuación

La de `PREREG-precio.md`, sin rebajar, con `combo_v4` como candidato: (1) MAE un 10 % menor que el mejor de LEAR y DNN
con Diebold-Mariano p < 0,05 frente a los dos; (2) media semanal mejor que OMIP en bruto y corregido; (3) al menos el
40 % del ahorro de lunes a viernes.

Se puntúa los sábados en `live/omie_v4/SCORE.md`, junto a v1, v2 y v3 en las mismas semanas. Las semanas de v1 sin v4 se
listan. Con menos de **12 semanas**, "no concluyente". Con cuatro previsores en prueba, que uno pase es más fácil por
azar: se informa siempre de los cuatro.

## Expectativa declarada de antemano

101 emisiones (2025-01-05 a 2026-12-06):

| | MAE €/MWh | Error de la media semanal |
|---|---|---|
| **Combinación v4** | **18,19** | 8,93 |
| `ours_v4` solo | 18,31 | 8,93 |
| Combinación v3 | 19,59 | 9,50 |
| Combinación v2 | 20,39 | 8,88 |
| Combinación v1 | 20,88 | 8,88 |
| DNN | 23,23 | 12,40 |
| LEAR | 23,37 | 11,25 |

- Meta 1: **pasa**, 21,7 % mejor que la DNN; DM p = 0,0000014 frente a LEAR y 0,000000000003 frente a DNN. Mejora a v3
  en 87 de 101 semanas (−1,39 €/MWh de media, t = −7,6) y en los ocho trimestres.
- Meta 2: **no pasa, por 0,013 €/MWh.** Su media semanal empata con OMIP: falla 0,013 más que en bruto y 0,043 menos que
  corregido (p = 0,98 y 0,93). **Que la cumpla en vivo es cara o cruz**, y con ella la meta completa.
- Meta 3: **pasa**, 71,9 % del ahorro posible.
- Banda del 80 %: cobertura 80,1 %, anchura media 64,5 €/MWh.
- No se llegó a la ambición de 17,6 €/MWh que se había fijado para 2025-26.
