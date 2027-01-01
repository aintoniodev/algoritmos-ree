# Prerregistro 8: las previsiones oficiales pasan a emitirse en GitHub

Escrito el 2027-01-01, antes del cambio. Ningún otro prerregistro se edita. Este fichero no autoriza ningún cambio en los
ficheros congelados ni reinicia ninguna cuenta.

## Qué cambia

- Desde el 2027-01-02, entre la emisión de las 09:50 y la de las 10:50, las previsiones de la víspera, la medianoche, r3
  y rich las emite y publica GitHub Actions (`tools/cloud.py`) en vez del ordenador. El cambio se aplaza si la noche
  anterior o la emisión de las 09:50 de ese día fallan en la nube. El primer commit `cloud:` de cada rama marca su inicio.
- El código, los datos, las horas de emisión y la prueba de fecha por commit son los mismos.
- Los modelos de cada mes se ajustan en la máquina que emite. Dos máquinas no dan exactamente los mismos números: para
  el 2027-01-02 la nube y el ordenador difieren 22 MW de media y 51 como máximo en la víspera; 5 como máximo en r3.
- **Las cuentas siguen**: `COUNT_FROM`, `MIDNIGHT_START`, `R3_START` y `RICH_START` no se mueven.

## Reserva

Mientras dure la reserva, el ordenador mira a las 09:55 si la previsión de la víspera está en `main`. Si no está, la
emite él con el mismo código. Solo hay una por día, la primera publicada, y cuenta si sale antes de las 10:00. La
decisión depende solo de que falte el fichero, nunca de sus números. La medianoche, r3 y rich no tienen reserva: lo que
la nube no emita es un fallo y se informa como tal.
