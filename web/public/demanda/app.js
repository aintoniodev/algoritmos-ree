// Draws the page from /demanda/datos.json and asks for it again every few minutes.
const SERIES = [
	['real', 'Real'],
	['morning', 'Previsión de las 09:50'],
	['midnight', 'Previsión de medianoche'],
	['hour_before', 'Una hora antes'],
	['ree', 'Oficial de Red Eléctrica'],
];
const STATES = { bien: ['✓ va bien', 'ok'], vigilar: ['! por detrás', 'warn'], mal: ['✕ mal', 'bad'], pronto: ['pronto para decirlo', 'muted'] };
const STALE_HOURS = 3;
const $ = (id) => document.getElementById(id);
const mw = (v) => (v == null ? '–' : Math.round(v).toLocaleString('es-ES', { useGrouping: 'always' }));
const tz = { timeZone: 'Europe/Madrid' };
const clock = (iso) => new Date(iso).toLocaleTimeString('es-ES', { ...tz, hour: '2-digit', minute: '2-digit' });
const dayName = (d) => new Date(`${d}T12:00:00Z`).toLocaleDateString('es-ES', { ...tz, weekday: 'long', day: 'numeric', month: 'long' });
const short = (d) => new Date(`${d}T12:00:00Z`).toLocaleDateString('es-ES', { ...tz, day: 'numeric', month: 'short' });
let data = null;
let shown = 1;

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

// Lines switched off from the legend; the choice lasts while the page is open.
const off = new Set();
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
	const day = data.days[shown];
	const box = $('chart');
	const hours = day.hours;
	const known = SERIES.filter(([k]) => hours.some((h) => h[k] != null));
	const has = known.filter(([k]) => !off.has(k));
	const values = hours.flatMap((h) => has.map(([k]) => h[k])).filter((v) => v != null);
	$('numbers').replaceChildren();
	legend(known);
	$('chart-note').textContent = '';
	if (!values.length) { box.replaceChildren(el('p', { className: 'muted' }, known.length ? 'Elige alguna línea en la leyenda.' : 'Todavía no hay datos de este día.')); return; }
	const w = box.clientWidth, h = box.clientHeight, left = 52, right = 10, top = 10, bottom = 26;
	const lo = Math.floor((Math.min(...values) - 300) / 2000) * 2000, hi = Math.ceil((Math.max(...values) + 300) / 2000) * 2000;
	const x = (i) => left + (i * (w - left - right)) / (hours.length - 1), y = (v) => top + ((hi - v) * (h - top - bottom)) / (hi - lo);
	const s = svg('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': `Demanda del ${dayName(day.day)}. Los valores están en la tabla.` });
	const step = (hi - lo) / 2000 > 7 ? 4000 : 2000;
	for (let v = lo; v <= hi; v += step) {
		s.append(svg('line', { x1: left, x2: w - right, y1: y(v), y2: y(v), class: 'grid' }), svg('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end', class: 'axis' }, mw(v)));
	}
	hours.forEach((r, i) => { if (i % (w < 520 ? 6 : 3) === 0) s.append(svg('text', { x: x(i), y: h - 6, 'text-anchor': 'middle', class: 'axis' }, r.hour)); });
	for (const [k] of [...has].reverse()) {
		let path = '', pen = false;
		hours.forEach((r, i) => { if (r[k] == null) pen = false; else { path += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(r[k]).toFixed(1)}`; pen = true; } });
		s.append(svg('path', { d: path, class: `l ${k}` }));
	}
	const cross = svg('line', { y1: top, y2: h - bottom, class: 'cross', visibility: 'hidden' });
	const dots = svg('g');
	s.append(cross, dots);
	const tip = el('div', { className: 'tip', hidden: true });
	const move = (e) => {
		const i = Math.max(0, Math.min(hours.length - 1, Math.round(((e.clientX - box.getBoundingClientRect().left - left) * (hours.length - 1)) / (w - left - right))));
		cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
		const on = has.filter(([k]) => hours[i][k] != null);
		dots.replaceChildren(...on.map(([k]) => svg('circle', { cx: x(i), cy: y(hours[i][k]), r: 5, class: `d ${k}` })));
		tip.replaceChildren(el('b', {}, hours[i].hour), ...on.map(([k, name]) => el('div', {}, el('span', {}, name), mw(hours[i][k]))));
		tip.hidden = false;
		const t = tip.offsetWidth;
		tip.style.left = `${x(i) + t + 16 > w ? Math.max(0, x(i) - t - 12) : x(i) + 12}px`;
	};
	const leave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.replaceChildren(); };
	box.onpointermove = move; box.onpointerdown = move; box.onpointerleave = leave;
	box.replaceChildren(s, tip);
	// Every forecast on the same hours, those that all of them and the real demand have.
	const rivals = known.filter(([k]) => k !== 'real');
	const n = hours.filter((r) => known.every(([k]) => r[k] != null));
	const errors = n.length && rivals.length < known.length ? rivals.map(([k, name]) => `${name}, ${mw(n.reduce((a, r) => a + Math.abs(r.real - r[k]), 0) / n.length)} MW`) : [];
	$('chart-note').textContent = `${dayName(day.day)}. Megavatios de media en cada hora.` + (errors.length ? ` Error medio en ${n.length === 1 ? 'la hora ya medida' : `las ${n.length} horas ya medidas`}: ${errors.join('; ')}.` : '');
	$('numbers').replaceChildren(table(['Hora', ...has.map(([, name]) => name)], hours.map((r) => [r.hour, ...has.map(([k]) => mw(r[k]))])));
}

function tabs() {
	$('tabs').replaceChildren(...['Ayer', 'Hoy', 'Mañana'].map((name, i) => el('button', { type: 'button', 'aria-pressed': String(i === shown), onclick: () => { shown = i; tabs(); chart(); $('tabs').children[i].focus(); } }, name)));
}

function numbers() {
	const now = data.now, next = data.next?.hours ?? [];
	$('now').textContent = mw(now?.mw);
	$('now-at').textContent = now ? `medido a las ${clock(now.at)}` : '';
	const hour = now ? `${String((Number(clock(now.at).slice(0, 2)) + 1) % 24).padStart(2, '0')}:00` : null;
	const soon = next.find((r) => r.hour === hour);
	$('soon').textContent = mw(soon?.mw);
	$('soon-at').textContent = soon ? `media de la hora de las ${soon.hour}` : 'sin previsión reciente';
	const rows = data.days[2].hours.filter((r) => r.morning != null);
	const top = rows.reduce((a, r) => (!a || r.morning > a.morning ? r : a), null);
	$('peak').textContent = mw(top?.morning);
	$('peak-at').textContent = top ? `${short(data.days[2].day)}, a las ${top.hour}` : 'sale cada día hacia las 09:55';
}

function scores() {
	const s = data.scores;
	if (!s) return;
	const names = { vispera: ['Las 09:50', 'Red Eléctrica'], medianoche: ['Medianoche (ensayo)', 'La de las 09:50'], rich: ['Una hora antes', 'Red Eléctrica'] };
	const list = s.products.filter((p) => names[p.key]);
	$('scores').replaceChildren(table(['Previsión', 'Días', 'Su error', 'Comparada con', 'Error de esa', 'Estado'], list.map((p) => {
		const [word, cls] = STATES[p.state] ?? ['', ''];
		return [names[p.key][0], String(p.days), mw(p.error), names[p.key][1], mw(p.rival_error), el('td', { className: cls }, word)];
	})));
	const v = list.find((p) => p.key === 'vispera');
	if (v?.by_day.length) {
		$('days').replaceChildren(el('h3', {}, 'La de las 09:50, día a día: error de cada previsión'), el('div', { className: 'scroll' }, table(['Día', 'La nuestra', 'Red Eléctrica', 'OpenSTEF', 'Nuestro modelo anterior'], [...v.by_day].reverse().slice(0, 30).map((r) => [short(r.day) + (r.late ? ' (tarde, no cuenta)' : ''), mw(r.gridfc), mw(r['REE D+1']), mw(r.OpenSTEF), mw(r['modelo anterior'])]))));
		$('notes').replaceChildren(...v.notes.map((t) => el('p', {}, t)));
	}
	$('review').textContent = `Cada ${s.every} días se revisa si se comporta como en las pruebas con años anteriores.`;
}

function render() {
	numbers(); tabs(); chart(); scores();
	const age = (Date.now() - new Date(data.updated)) / 36e5;
	$('stale').hidden = age < STALE_HOURS;
	$('stale').textContent = `Estos datos no se actualizan desde el ${short(data.updated.slice(0, 10))} a las ${clock(data.updated)}. El ordenador que los calcula puede estar apagado.`;
	$('updated').textContent = `Actualizado el ${short(data.updated.slice(0, 10))} a las ${clock(data.updated)}. Se actualiza cada hora.`;
}

async function load() {
	try {
		const r = await fetch('/demanda/datos.json');
		if (!r.ok) throw new Error(r.status);
		data = await r.json();
		render();
	} catch (e) {
		console.error(e);
		if (!data) { $('stale').hidden = false; $('stale').textContent = 'No se han podido cargar los datos. Prueba dentro de unos minutos.'; }
	}
}
load();
setInterval(load, 5 * 60 * 1000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
let timer;
addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => data && chart(), 150); });
