# gridfc

Previsión de la demanda eléctrica española hora a hora, comparada con las previsiones propias de REE.

## Nuestras previsiones

**Previsión de la víspera**:
La previsión de las 24 horas del día D, emitida el día anterior a las 09:50.
_Avoid_: day-ahead (en prosa en español), D+1 (reservado para la de REE)

**Intradía**:
La corrección de la previsión de la víspera para las 6 horas siguientes, emitida cada hora a partir de la demanda ya medida.
_Avoid_: previsión horaria

**Previsión revisada**:
La previsión de las 24 horas siguientes a cada emisión, que se rehace cada hora con lo medido y lo publicado hasta ese momento.
_Avoid_: previsión que se va rehaciendo, rolling forecast

**Emisión**:
Una previsión concreta con su hora de emisión, subida a git antes de la primera hora que predice.

**Antelación**:
El tiempo entre una emisión y la hora que predice.
_Avoid_: horizonte (salvo como número de horas h), lead time

## Las de REE

**Prevista de REE**:
La previsión que REE publica y va revisando durante el día.

**Prevista a la misma antelación**:
El valor que la Prevista de REE daba para una hora en el momento de nuestra emisión, guardado en ese momento.

**Valor final**:
Lo último que REE publica de su Prevista para una hora; se sigue revisando hasta después de pasada esa hora, así que no es una previsión pura.
_Avoid_: Prevista final (en comparaciones, decir siempre "valor final")

**H+3 de REE**:
La previsión intradía oficial de REE, publicada unas 2-3 horas antes de cada hora y que no se revisa después.

**D+1 de REE**:
La previsión diaria oficial de REE para el día siguiente, publicada hacia las 11:00, que no se revisa durante el día.
