# Prerregistro 7: el primer día de cada mes y la emisión tardía del 1 de enero de 2027

Escrito el 2026-12-31, después del fallo que describe. Ningún otro prerregistro se edita. Este fichero no autoriza
ningún cambio en los ficheros congelados ni reinicia ninguna cuenta.

## Qué pasó

El 2026-12-31 a las 09:25 y a las 09:50 no salió la previsión del 2027-01-01, ni en el ordenador ni en la nube.
`gridfc.data.load_ree_5min` pide a apidatos la demanda de todos los meses hasta el del día previsto. El 1 de enero cae en
un mes que aún no había empezado: apidatos contesta 502 y el código congelado se para. Era la primera emisión para un día
1. Habría pasado cada fin de mes, también en la emisión de medianoche, que lee los datos con la misma función.

## Qué cambia

- Las dos emisiones y sus preparaciones se lanzan con `tools/ops/job.py`, fuera del código congelado. Cuando el código
  pide un mes que no ha empezado, contesta que no hay muestras, sin preguntar a REE. El resto de peticiones pasan igual.
- No cambian los modelos, los datos que se usan, la hora de corte ni la hora de emisión. Cualquier día que no sea el
  último de un mes, la previsión es la misma que sin el lanzador.
- **Las cuentas siguen**: `COUNT_FROM`, `MIDNIGHT_START`, `R3_START` y `RICH_START` no se mueven.

## Excepción: el 2027-01-01 se emite tarde

`PREREG.md` dice que un día sin fichero es un día perdido y no se rellena después. Se hace una excepción, una sola vez,
decidida antes de conocer la demanda de ese día:

- `gridfc.live` se ejecuta el 2026-12-31 después de las 10:00, con la demanda publicada hasta las 10:00, su hora nominal.
- El fichero queda marcado `late: True`. **No entra en la cuenta de la víspera**, como toda emisión tardía.
- **Motivo:** la medianoche, r3 y rich corrigen esa previsión. Sin ella, la medianoche del 2027-01-01 no sale, r3 no
  emite desde las 18:50 del 31 y rich se queda sin horas.
- **La medianoche, r3 y rich sí cuentan ese día** si salen a su hora. Su base es la emitida horas antes de las suyas y no
  usa nada posterior a las 10:00 del día 31. Las cuentas de la medianoche y de r3 empiezan ese día.

La regla de `PREREG.md` sigue en pie para cualquier otro día.
