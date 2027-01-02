# Web

`aintonio.dev/demanda`, servida por un Worker propio (`aintonio-redelectrica`) delante de la web principal, que no se toca.

- `public/demanda.html` y `public/demanda/`: la página, sin compilación ni dependencias. `base.css` y `page.css` los
  comparte con `/precio`; lo demás va en `more.css`, que `/precio` también carga.
- `src/index.js`: sirve las páginas y, en `/demanda/datos.json`, el fichero `datos.json` de la rama `live/web`.
- Los datos los genera cada hora `tools/web_data.py` en GitHub Actions (`.github/workflows/forecast.yml`).
  Actualizarlos no exige desplegar.

Desplegar solo cuando cambia la página: `cd web && npx wrangler deploy`. Probar en local: `npx wrangler dev`.

`aintonio.dev/precio` va en el mismo Worker: `public/precio.html` y `public/precio/`. Sus datos (`precio.json`, rama
`live/web-precio`) los genera cada hora GitHub Actions (`.github/workflows/price-page.yml`, `tools/omie_web.py`), sin
ningún ordenador encendido ni secretos.
