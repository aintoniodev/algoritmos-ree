// Draws the page from /precio/datos.json (written by tools/omie_web.py) and asks for it again every few minutes.
const NAMES = { v1: 'v1 (oficial)', v2: 'v2', v3: 'v3', v4: 'v4', lear: 'LEAR', dnn: 'DNN', omip: 'OMIP', copia: 'Copiar la semana pasada' };
const BANDS = ['v1', 'v2', 'v3', 'v4'];
const ORDER = Object.keys(NAMES);
// [key, name, colour class shared with /demanda]
const LINES = [['real', 'Precio real', 'real'], ['v1', 'v1 (oficial)', 'morning'], ['v4', 'v4', 'midnight'], ['omip', 'OMIP', 'ree'],
	['v2', 'v2', 'hour_before'], ['v3', 'v3', 'x1'], ['lear', 'LEAR', 'x2'], ['dnn', 'DNN', 'x3'], ['copia', 'Copiar la semana pasada', 'x4']];
const STALE_HOURS = 6;
const $ = (id) => document.getElementById(id);
const tz = { timeZone: 'Europe/Madrid' };
const eur = (v) => (v == null ? '–' : v.toLocaleString('es-ES', { minimumFractionDigits: 1, maximumFractionDigits: 1 }));
const two = (v) => (v == null ? '–' : v.toLocaleString('es-ES', { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)} %`.replace('-', '−'));
const clock = (iso) => new Date(iso).toLocaleTimeString('es-ES', { ...tz, hour: '2-digit', minute: '2-digit' });
const day = (d, opts) => new Date(`${d}T12:00:00Z`).toLocaleDateString('es-ES', { ...tz, ...opts });
const short = (d) => day(d, { day: 'numeric', month: 'short' });
const weekday = (d) => day(d, { weekday: 'short', day: 'numeric' });
const plural = (n) => `${n} ${n === 1 ? 'semana' : 'semanas'}`;
let data = null;
let shown = null;
let band = 'v1';

function el(tag, props = {}, ...kids) {
	const e = document.createElement(tag);
	for (const [k, v] of Object.entries(props)) k in e ? (e[k] = v) : e.setAttribute(k, v);
	e.append(...kids);
	return e;
}
function svg(tag, props = {}, text) {
	const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
	for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
	if (text != null) e.textContent = text;
	return e;
}
const table = (head, rows) =>
	el('table', {}, el('thead', {}, el('tr', {}, ...head.map((h) => el('th', { scope: 'col' }, h)))),
		el('tbody', {}, ...rows.map((r) => el('tr', {}, ...r.map((c) => (c instanceof Node ? c : el('td', {}, c)))))));
const week = () => data.semanas.find((w) => w.emision === shown) ?? data.semanas[0];
const present = (models) => ORDER.filter((k) => models[k]);
// The cells of a column. The best one is marked with a tick, not only with colour; `better` is null for no mark.
function column(values, show = eur, better = Math.min) {
	const known = values.filter((v) => v != null);
	const best = better && known.length > 1 ? better(...known) : null;
	return values.map((v) => (v != null && v === best ? el('td', { className: 'best' }, `✓ ${show(v)}`) : el('td', {}, show(v))));
}
// One row per model from a list of columns.
const byModel = (models, head, columns) => table(['Previsión', ...head], models.map((k, i) => [NAMES[k], ...columns.map((c) => c[i])]));

// Lines switched off from the legend; the choice lasts while the page is open.
const off = new Set(['v2', 'v3', 'lear', 'dnn', 'copia']);
function legend(series, ...extra) {
	$('legend').replaceChildren(...series.map(([k, name, cls = k]) => {
		const s = svg('svg', { width: 22, height: 4, 'aria-hidden': 'true' });
		s.append(svg('line', { x1: 1, x2: 21, y1: 2, y2: 2, class: `l ${cls}` }));
		const b = el('button', { type: 'button', 'aria-pressed': String(!off.has(k)) }, s, name);
		b.onclick = () => { off.has(k) ? off.delete(k) : off.add(k); chart(); [...$('legend').querySelectorAll('button')].find((e) => e.textContent === name)?.focus(); };
		return el('li', {}, b);
	}), ...extra);
}

function chart() {
	const w = week(), box = $('chart'), n = w.horas_utc.length;
	const known = LINES.filter(([k]) => (k === 'real' ? w.real.horas.some((v) => v != null) : w.modelos[k]));
	const series = known.filter(([k]) => !off.has(k)).map(([k, name, cls]) => {
		const m = k === 'real' ? w.real : w.modelos[k];
		return m && [name, cls, m.horas ?? Array(n).fill(m.media)];
	}).filter((s) => s && s[2].some((v) => v != null));
	const { lo80 = [], hi80 = [] } = w.modelos[band] ?? {};
	legend(known, ...(lo80.length ? [el('li', { className: 'muted' }, `Zona clara: banda del 80 % de la ${band}`)] : []));
	if (!series.length) { box.replaceChildren(el('p', { className: 'muted' }, 'Elige alguna línea en la leyenda.')); return; }
	const all = [...series.flatMap((s) => s[2]), ...lo80, ...hi80].filter((v) => v != null);
	const W = box.clientWidth, H = box.clientHeight, left = 44, right = 10, top = 10, bottom = 26;
	const lo = Math.floor(Math.min(0, ...all) / 50) * 50, hi = Math.ceil(Math.max(...all) / 50) * 50;
	const x = (i) => left + (i * (W - left - right)) / (n - 1), y = (v) => top + ((hi - v) * (H - top - bottom)) / (hi - lo);
	const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Precio de la semana del ${short(w.dias[0])}. Las medias de cada día están en la tabla.` });
	for (let v = lo; v <= hi; v += hi - lo > 350 ? 100 : 50) {
		s.append(svg('line', { x1: left, x2: W - right, y1: y(v), y2: y(v), class: 'grid' }), svg('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end', class: 'axis' }, v));
	}
	const localDay = w.horas_utc.map((t) => new Date(t).toLocaleDateString('sv-SE', tz));
	for (const d of w.dias) {
		const i = localDay.indexOf(d);
		if (i) s.append(svg('line', { x1: x(i), x2: x(i), y1: top, y2: H - bottom, class: 'grid' }));
		s.append(svg('text', { x: x(i + 12), y: H - 6, 'text-anchor': 'middle', class: 'axis' }, W < 520 ? day(d, { weekday: 'short' }) : weekday(d)));
	}
	if (lo80.length) {
		const pt = (v, i) => `${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
		s.append(svg('path', { d: `M${hi80.map(pt).join('L')}L${lo80.map(pt).reverse().join('L')}Z`, class: `band ${LINES.find(([k]) => k === band)[2]}` }));
	}
	for (const [, cls, values] of [...series].reverse()) {
		let path = '', pen = false;
		values.forEach((v, i) => { if (v == null) pen = false; else { path += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`; pen = true; } });
		s.append(svg('path', { d: path, class: `l ${cls}` }));
	}
	const cross = svg('line', { y1: top, y2: H - bottom, class: 'cross', visibility: 'hidden' });
	const dots = svg('g');
	s.append(cross, dots);
	const tip = el('div', { className: 'tip', hidden: true });
	box.onpointermove = box.onpointerdown = (e) => {
		const i = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - box.getBoundingClientRect().left - left) * (n - 1)) / (W - left - right))));
		cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
		const on = series.filter((r) => r[2][i] != null);
		dots.replaceChildren(...on.map((r) => svg('circle', { cx: x(i), cy: y(r[2][i]), r: 5, class: `d ${r[1]}` })));
		tip.replaceChildren(el('b', {}, `${weekday(localDay[i])}, ${clock(w.horas_utc[i])}`), ...on.map((r) => el('div', {}, el('span', {}, r[0]), eur(r[2][i]))));
		tip.hidden = false;
		const t = tip.offsetWidth;
		tip.style.left = `${x(i) + t + 16 > W ? Math.max(0, x(i) - t - 12) : x(i) + 12}px`;
	};
	box.onpointerleave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.replaceChildren(); };
	box.replaceChildren(s, tip);
	const inside = w.modelos[band]?.en_banda;
	$('chart-note').textContent = `Emitida el ${short(w.emision)}. Euros por megavatio hora.` + (inside == null ? '' : ` El precio real cayó dentro de la banda de la ${band} el ${Math.round(inside * 100)} % de las horas.`);
}

function tables() {
	const w = week(), models = present(w.modelos);
	$('days-table').replaceChildren(table(['', ...w.dias.map(weekday), 'Media'], [
		['Precio real', ...w.real.dias.map(eur), w.completa ? eur(w.real.media) : '–'],
		...models.map((k) => [NAMES[k], ...w.modelos[k].dias.map(eur), eur(w.modelos[k].media)]),
	]));
	const of = (key) => models.map((k) => w.modelos[k][key]);
	$('week-table').replaceChildren(byModel(models, ['Error por hora', 'Frente a copiar', 'Error en la media semanal', 'Día barato elegido', 'Ahorro ese día', 'Del ahorro posible'], [
		column(of('mae')), column(of('rmae'), two, null), column(of('error_media')),
		of('dia_barato').map((d) => (d ? weekday(d) : '–')), column(of('ahorro'), eur, null), column(of('captura'), pct, null),
	]));
	$('week-note').textContent = w.completa
		? `En €/MWh. El laborable más barato fue el ${day(w.real.dia_barato, { weekday: 'long', day: 'numeric' })}.`
		: w.dias_publicados ? `Semana en curso: ${w.dias_publicados} de 7 días publicados. El error es el de esos días.` : 'Todavía no hay precios reales de esta semana. OMIE publica cada día los del siguiente.';
	const own = BANDS.filter((k) => w.modelos[k]), bandOf = (key) => own.map((k) => w.modelos[k][key]);
	$('band-table').replaceChildren(byModel(own, ['Horas dentro', 'Ancho medio, €/MWh', 'Nota'], [
		column(bandOf('en_banda'), pct, null), column(bandOf('ancho_banda'), eur, null), column(bandOf('nota_banda')),
	]));
	const r = data.resumen, tot = present(r.modelos);
	// No winner is marked until there are enough weeks, and then only among models with the same number of them.
	const sum = (key, show, better = Math.min) => {
		const marked = r.concluyente ? column(tot.map((k) => (r.modelos[k].semanas === r.semanas ? r.modelos[k][key] : null)), show, better) : [];
		return tot.map((k, i) => (r.concluyente && r.modelos[k].semanas === r.semanas ? marked[i] : el('td', {}, show(r.modelos[k][key]))));
	};
	const weeks = tot.map((k) => String(r.modelos[k].semanas));
	$('total-table').replaceChildren(tot.length ? byModel(tot, ['Semanas', 'Acierto relativo', 'Error por hora', 'Frente a copiar', 'Error en la media semanal'], [
		weeks, sum('relativo', two), sum('mae', eur), sum('rmae', two), sum('error_media', eur),
	]) : el('p', { className: 'muted' }, 'Todavía no hay ninguna semana cerrada.'));
	$('total-more').replaceChildren(byModel(tot, ['Semanas', 'Ahorro medio', 'Del ahorro posible', 'Horas dentro de la banda', 'Ancho de la banda', 'Nota de la banda'], [
		weeks, sum('ahorro', eur, Math.max), sum('captura', pct, Math.max), sum('en_banda', pct, null), sum('ancho_banda', eur, null), sum('nota_banda', eur),
	]));
	$('total-note').textContent = r.concluyente
		? `Media de ${plural(r.semanas)} cerradas, en €/MWh.`
		: `No concluyente: ${plural(r.semanas)} de las ${r.minimo} que hacen falta. Con tan pocas el azar pesa mucho, así que no se marca ganador.`;
}

// The official model and the main challenger, side by side and with the same weight.
const TOP = [['v1', 'v1, oficial'], ['v4', 'v4, a prueba']];
const both = (id, value) => $(id).replaceChildren(...TOP.map(([k, name]) => el('span', { className: 'duo' }, el('span', {}, name), el('b', {}, value(k)))));
function headline() {
	const w = data.semanas[0], m = w.modelos;
	both('mean', (k) => eur(m[k]?.media));
	$('mean-at').textContent = `Del ${short(w.dias[0])} al ${short(w.dias.at(-1))}.` + (m.omip ? ` OMIP dice ${eur(m.omip.media)}.` : '');
	both('cheap', (k) => (m[k] ? day(m[k].dia_barato, { weekday: 'long' }) : '–'));
	$('cheap-at').textContent = TOP.filter(([k]) => m[k]).map(([k]) => `${k}: ${short(m[k].dia_barato)}, ${eur(m[k].dias[w.dias.indexOf(m[k].dia_barato)])} €/MWh previstos.`).join(' ');
	// Only closed weeks that both forecast, so the two numbers can be compared.
	const shared = data.semanas.filter((s) => s.completa && TOP.every(([k]) => s.modelos[k]));
	const mean = (k) => (shared.length ? shared.reduce((t, s) => t + s.modelos[k].mae, 0) / shared.length : null);
	both('error', (k) => eur(mean(k)));
	$('error-at').textContent = shared.length
		? `En ${shared.length === 1 ? 'la única semana cerrada' : `las ${plural(shared.length)} cerradas`} que comparten. LEAR ${eur(mean('lear'))}, DNN ${eur(mean('dnn'))}.` + (data.resumen.concluyente ? '' : ' Aún no decide nada.')
		: 'Aún no comparten ninguna semana cerrada.';
}

function render() {
	if (!data.semanas.some((w) => w.emision === shown)) shown = data.semanas[0].emision;
	$('week').replaceChildren(...data.semanas.map((w) => el('option', { value: w.emision, selected: w.emision === shown }, `${short(w.dias[0])} – ${short(w.dias.at(-1))}`)));
	const bands = BANDS.filter((k) => week().modelos[k]?.lo80);
	$('band').replaceChildren(...bands.map((k) => el('option', { value: k, selected: k === band }, NAMES[k])), el('option', { value: '', selected: !bands.includes(band) }, 'Ninguna'));
	headline(); chart(); tables();
	const when = `el ${new Date(data.updated).toLocaleDateString('es-ES', { ...tz, day: 'numeric', month: 'short' })} a las ${clock(data.updated)}`;
	$('stale').hidden = (Date.now() - new Date(data.updated)) / 36e5 < STALE_HOURS;
	$('stale').textContent = `Estos datos no se actualizan desde ${when}.`;
	$('updated').textContent = `Actualizado ${when}.`;
}

async function load() {
	try {
		const r = await fetch('/precio/datos.json');
		if (!r.ok) throw new Error(r.status);
		data = await r.json();
		render();
	} catch (e) {
		console.error(e);
		if (!data) { $('stale').hidden = false; $('stale').textContent = 'No se han podido cargar los datos. Prueba dentro de unos minutos.'; }
	}
}
$('week').onchange = (e) => { shown = e.target.value; render(); };
$('band').onchange = (e) => { band = e.target.value; chart(); };
load();
setInterval(load, 5 * 60 * 1000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
let timer;
addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => data && chart(), 150); });
