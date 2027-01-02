// Draws the page from /demanda/datos.json and asks for it again every few minutes.
// [key, name, role].  The role goes wherever the forecast is named.
const SERIES = [
	['real', 'Real', ''],
	['morning', 'La de las 09:50', 'oficial'],
	['midnight', 'La de medianoche', 'a prueba'],
	['hour_before', 'Una hora antes', 'oficial'],
	['hour_before_r3', 'Una hora antes, r3', 'a prueba'],
	['ree', 'Red Eléctrica', ''],
];
const label = (name, role) => (role ? `${name} (${role})` : name);
const STATES = { bien: ['✓ va bien', 'ok'], vigilar: ['! por detrás', 'warn'], mal: ['✕ mal', 'bad'], pronto: ['pronto para decirlo', 'muted'] };
// Names of the products and rivals of tools/daily_report.py.
const PRODUCTS = { vispera: 'La de las 09:50', medianoche: 'La de medianoche', rich: 'Una hora antes', r3: 'Una hora antes, r3' };
const RIVALS = { 'REE D+1': 'Red Eléctrica', REE: 'Red Eléctrica', 'modelo anterior': 'Nuestro modelo anterior', 'la de las 09:50': 'La de las 09:50 (oficial)', rich: 'Una hora antes (oficial)' };
const rivalName = (r) => RIVALS[r] ?? r;
const STALE_HOURS = 3;
const $ = (id) => document.getElementById(id);
const mw = (v) => (v == null ? '–' : Math.round(v).toLocaleString('es-ES', { useGrouping: 'always' }));
const pct = (v) => (v == null ? '–' : `${Math.round(Math.abs(v) * 100)} %`);
const signed = (v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${mw(Math.abs(v))}`;
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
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
const off = new Set(['hour_before_r3']);
function legend(series, ...extra) {
	$('legend').replaceChildren(...series.map(([k, name, cls = k]) => {
		const s = svg('svg', { width: 22, height: 4, 'aria-hidden': 'true' });
		s.append(svg('line', { x1: 1, x2: 21, y1: 2, y2: 2, class: `l ${cls}` }));
		const b = el('button', { type: 'button', 'aria-pressed': String(!off.has(k)) }, s, name);
		b.onclick = () => { off.has(k) ? off.delete(k) : off.add(k); chart(); [...$('legend').querySelectorAll('button')].find((e) => e.textContent === name)?.focus(); };
		return el('li', {}, b);
	}), ...extra);
}

const cls = (k) => (k === 'hour_before_r3' ? 'x1' : k);
function chart() {
	const day = data.days[shown];
	const box = $('chart');
	const hours = day.hours;
	const known = SERIES.filter(([k]) => hours.some((h) => h[k] != null)).map(([k, name, role]) => [k, label(name, role)]);
	const has = known.filter(([k]) => !off.has(k));
	const band = !off.has('morning') && hours.every((h) => h.lo != null && h.hi != null);
	const values = hours.flatMap((h) => [...has.map(([k]) => h[k]), ...(band ? [h.lo, h.hi] : [])]).filter((v) => v != null);
	legend(known.map(([k, name]) => [k, name, k === 'hour_before_r3' ? 'x1' : k]), ...(band ? [el('li', { className: 'muted' }, 'Zona clara: banda del 80 % de la de las 09:50 (a prueba)')] : []));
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
	if (band) {
		const edge = (k) => hours.map((r, i) => `${x(i).toFixed(1)} ${y(r[k]).toFixed(1)}`);
		s.append(svg('path', { d: `M${edge('hi').join('L')}L${edge('lo').reverse().join('L')}Z`, class: 'band80' }));
	}
	for (const [k] of [...has].reverse()) {
		let path = '', pen = false;
		hours.forEach((r, i) => { if (r[k] == null) pen = false; else { path += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(r[k]).toFixed(1)}`; pen = true; } });
		s.append(svg('path', { d: path, class: `l ${cls(k)}` }));
	}
	const cross = svg('line', { y1: top, y2: h - bottom, class: 'cross', visibility: 'hidden' });
	const dots = svg('g');
	s.append(cross, dots);
	const tip = el('div', { className: 'tip', hidden: true });
	const move = (e) => {
		const i = Math.max(0, Math.min(hours.length - 1, Math.round(((e.clientX - box.getBoundingClientRect().left - left) * (hours.length - 1)) / (w - left - right))));
		cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
		const on = has.filter(([k]) => hours[i][k] != null);
		dots.replaceChildren(...on.map(([k]) => svg('circle', { cx: x(i), cy: y(hours[i][k]), r: 5, class: `d ${cls(k)}` })));
		tip.replaceChildren(el('b', {}, hours[i].hour), ...on.map(([k, name]) => el('div', {}, el('span', {}, name), mw(hours[i][k]))), ...(band ? [el('div', {}, el('span', {}, 'Banda del 80 %'), `${mw(hours[i].lo)} a ${mw(hours[i].hi)}`)] : []));
		tip.hidden = false;
		const t = tip.offsetWidth;
		tip.style.left = `${x(i) + t + 16 > w ? Math.max(0, x(i) - t - 12) : x(i) + 12}px`;
	};
	const leave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.replaceChildren(); };
	box.onpointermove = move; box.onpointerdown = move; box.onpointerleave = leave;
	box.replaceChildren(s, tip);
	$('chart-note').textContent = `${dayName(day.day)}. Megavatios de media en cada hora.`;
}

// Fills one of the folded blocks: a takeaway on the closed line, the detail inside.
function fill(id, takeaway, ...kids) {
	const d = $(id);
	d.hidden = !kids.length;
	d.querySelector('small').textContent = takeaway;
	d.lastElementChild.replaceChildren(...kids);
}
const wide = (...args) => el('div', { className: 'scroll' }, table(...args));
const text = (t) => el('p', { className: 'muted small' }, t);

// What each forecast said about the chosen day, oldest first, at its highest hour.
function versions() {
	const day = data.days[shown], hours = day.hours, name = ['ayer', 'hoy', 'mañana'][shown];
	const base = hours.every((h) => h.real != null) ? 'real' : 'morning';
	const top = hours.reduce((a, r) => (r[base] != null && (!a || r[base] > a[base]) ? r : a), null);
	const list = SERIES.filter(([k]) => k !== 'real' && hours.some((h) => h[k] != null));
	const same = hours.filter((r) => r.real != null && list.every(([k]) => r[k] != null));
	if (!top || !list.length) return fill('d-versions', '');
	const issued = (k) => {
		const at = day.issued?.[k];
		if (at) return `${short(new Date(at).toLocaleDateString('sv-SE', tz))}, ${clock(at)}`;
		return k.startsWith('hour_before') ? 'unos 10 minutos antes de la hora previa' : '–';
	};
	const error = (k) => (same.length ? same.reduce((a, r) => a + Math.abs(r.real - r[k]), 0) / same.length : null);
	fill('d-versions', `Qué decía cada una para ${name} a las ${top.hour}`,
		wide(['Previsión', 'Publicada', `Decía para las ${top.hour}`, `Error medio (${plural(same.length, 'hora', 'horas')})`], [
			...list.map(([k, n, role]) => [label(n, role), issued(k), mw(top[k]), mw(error(k))]),
			...(top.real != null ? [['Real', '–', mw(top.real), '–']] : []),
		]),
		text(`Las ${top.hour} es la hora más alta ${base === 'real' ? 'que se midió' : 'según la previsión de las 09:50'}. El error usa solo las horas que ya están medidas y que tienen todas las previsiones. La hora de publicación es la que quedó registrada en el repositorio público.`));
}

function numbersTable() {
	const hours = data.days[shown].hours;
	const known = SERIES.filter(([k]) => hours.some((h) => h[k] != null));
	const band = hours.some((h) => h.lo != null);
	fill('d-numbers', dayName(data.days[shown].day), wide(['Hora', ...known.map(([, n, role]) => label(n, role)), ...(band ? ['Banda del 80 %'] : [])],
		hours.map((r) => [r.hour, ...known.map(([k]) => mw(r[k])), ...(band ? [`${mw(r.lo)} a ${mw(r.hi)}`] : [])])));
}
const dayBlocks = () => { chart(); versions(); numbersTable(); };

function tabs() {
	$('tabs').replaceChildren(...['Ayer', 'Hoy', 'Mañana'].map((name, i) => el('button', { type: 'button', 'aria-pressed': String(i === shown), onclick: () => { shown = i; tabs(); dayBlocks(); $('tabs').children[i].focus(); } }, name)));
}

function numbers() {
	const now = data.now, next = data.next?.hours ?? [];
	$('now').textContent = mw(now?.mw);
	$('now-at').textContent = now ? `medido a las ${clock(now.at)}` : '';
	const hour = now ? `${String((Number(clock(now.at).slice(0, 2)) + 1) % 24).padStart(2, '0')}:00` : null;
	const soon = next.find((r) => r.hour === hour);
	$('soon').textContent = mw(soon?.mw);
	$('soon-at').textContent = soon ? `hora de las ${soon.hour}, previsión oficial` : 'sin previsión reciente';
	const rows = data.days[2].hours.filter((r) => r.morning != null);
	const top = rows.reduce((a, r) => (!a || r.morning > a.morning ? r : a), null);
	$('peak').textContent = mw(top?.morning);
	$('peak-at').textContent = top ? `${short(data.days[2].day)}, a las ${top.hour}, previsión oficial` : 'sale cada día hacia las 09:55';
}

const less = (v) => (v == null ? '–' : v === 0 ? 'igual' : `${pct(v)} ${v > 0 ? 'menos' : 'más'}`);
const range = (m) => (m ? `de ${signed(m[0])} a ${signed(m[1])} MW` : 'faltan días');
const VERDICT = { 'falla menos': 'ok', 'falla más': 'bad' };

function scores() {
	const s = data.scores;
	if (!s) return;
	const all = Object.keys(PRODUCTS).map((k) => s.products.find((p) => p.key === k)).filter((p) => p?.versus);
	const of = (k) => all.find((p) => p.key === k);
	const v = of('vispera');
	const name = (p) => label(PRODUCTS[p.key], p.role);
	const main = v?.versus.find((x) => x.rival === v.rival && x.days);
	if (main) {
		$('result').textContent = `En ${plural(main.days, 'día', 'días')}, nuestra previsión oficial de las 09:50 ha fallado ${mw(main.error)} MW de media, ${main.skill === 0 ? 'lo mismo' : `un ${less(main.skill)}`} que Red Eléctrica. ` +
			(main.verdict === 'aún no se sabe' ? 'Aún no se sabe si es por azar.' : 'La diferencia es mayor de lo que explica el azar.') + (v.counted < v.rule_days ? ` El veredicto pide ${v.rule_days} días.` : '');
	}
	const pairs = all.flatMap((p) => p.versus.filter((x) => x.days).map((x) => [name(p), rivalName(x.rival), String(x.days), mw(x.error), mw(x.rival_error), less(x.skill), range(x.margin), el('td', { className: VERDICT[x.verdict] ?? 'muted' }, x.verdict)]));
	fill('d-versus', main ? `Las 09:50: ${less(main.skill)} error que Red Eléctrica, en ${plural(main.days, 'día', 'días')}` : '', ...(pairs.length ? [
		wide(['Previsión', 'Frente a', 'Días', 'Su error', 'El de la otra', 'Falla', 'Ventaja (95 %)', '¿Seguro?'], pairs),
		text('Error medio en megavatios. Cada pareja se compara solo en los días que tienen las dos, y no entran los días en que la primera salió tarde. La ventaja es cuánto menos falla cada día, con un margen del 95 % que vale aunque se mire a diario: mientras incluya el cero, puede ser azar.'),
		el('h3', {}, 'Cómo va la prueba de cada una'),
		wide(['Previsión', 'Días que cuentan', 'A tiempo', 'Revisión semanal', 'Por qué'], all.map((p) => {
			const [word, c] = STATES[p.state] ?? ['', ''];
			return [name(p), `${Math.min(p.counted, p.rule_days)} de ${p.rule_days}`, `${p.on_time} de ${p.issued}`, el('td', { className: c }, word), el('td', { className: 'why' }, p.why.replace(/\brich\b/, 'la oficial'))];
		})),
		...all.flatMap((p) => p.notes.map((t) => text(`${PRODUCTS[p.key]}. ${t}`))),
	] : []));

	const peaks = v?.peak ?? [];
	const hits = (k) => peaks.filter((r) => r[`${k}_hour`] === r.real_hour).length;
	const miss = (k) => peaks.reduce((a, r) => a + Math.abs(r[k] - r.real), 0) / peaks.length;
	fill('d-peak', peaks.length ? `Acertamos la hora ${hits('ours')} de ${plural(peaks.length, 'día', 'días')}; Red Eléctrica, ${hits('ree')}` : '', ...(peaks.length ? [
		text(`El pico es la hora de más demanda, la que obliga a tener más centrales listas. De media, la de las 09:50 (oficial) falla su tamaño por ${mw(miss('ours'))} MW y Red Eléctrica por ${mw(miss('ree'))} MW. Salen todos los días que cuentan y que tienen las dos previsiones.`),
		wide(['Día', 'Hora real', 'La nuestra', 'Red Eléctrica', 'Pico real, MW', 'Fallo nuestro, MW', 'Fallo de Red Eléctrica, MW'], [...peaks].reverse().map((r) => {
			const hour = (k) => `${r[`${k}_hour`] === r.real_hour ? '✓ ' : ''}${r[`${k}_hour`]}`;
			return [short(r.day), r.real_hour, hour('ours'), hour('ree'), mw(r.real), signed(r.ours - r.real), signed(r.ree - r.real)];
		})),
	] : []));

	const b = v?.band;
	fill('d-band', b ? (b.hours ? `Promete el ${pct(b.promised)} de las horas; en vivo va por el ${pct(b.hit)}` : `Promete el ${pct(b.promised)} de las horas; la cuenta en vivo empieza el ${short(b.from)}`) : '', ...(b ? [
		wide(['Banda de la de las 09:50 (a prueba)', 'Horas dentro', 'Anchura media, MW', 'Horas medidas'], [
			['Lo que promete', pct(b.promised), '–', '–'],
			['En vivo', pct(b.hit), mw(b.width), mw(b.hours)],
			['En las pruebas, con años que no había visto', pct(b.tests.hit), mw(b.tests.width), mw(b.tests.hours)],
		]),
		text('Una banda buena cumple lo que promete y además es estrecha. Sale de los errores de las pruebas de 2021 a 2026, con un margen para cada hora del día. En las pruebas ya acertó algo menos de lo prometido.'),
	] : []));

	const rich = of('rich')?.by_horizon ?? [], r3 = of('r3')?.by_horizon ?? [];
	const at = (list, h) => list.find((r) => r.h === h);
	const steps = [...new Set([...rich, ...r3].map((r) => r.h))].sort((x, y) => x - y);
	const first = at(rich, 1), last = at(rich, 6);
	fill('d-horizon', first && last ? `La oficial pasa de ${mw(first.gridfc)} MW de error a 1 hora a ${mw(last.gridfc)} a 6 horas` : '', ...(steps.length ? [
		el('h3', {}, 'La oficial, frente a Red Eléctrica'),
		wide(['Con cuánta antelación', 'Horas en común', 'Una hora antes (oficial), MW', 'Red Eléctrica, MW', 'Falla'], rich.map((r) => [plural(r.h, 'hora', 'horas'), mw(r.hours), mw(r.gridfc), mw(r.rival), less(1 - r.gridfc / r.rival)])),
		el('h3', {}, 'La que está a prueba, frente a la oficial'),
		wide(['Con cuánta antelación', 'Horas en común', 'r3 (a prueba), MW', 'Oficial, MW', 'Falla'], r3.map((r) => [plural(r.h, 'hora', 'horas'), mw(r.hours), mw(r.gridfc), mw(r.rival), less(1 - r.gridfc / r.rival)])),
		text('Cada tabla usa sus propias horas en común, así que la oficial puede salir con cifras algo distintas en una y en otra.'),
	] : []));

	const list = [...(v?.by_day ?? [])].reverse().slice(0, 30);
	fill('d-days', list.length ? `Error de cada previsión en los últimos ${plural(list.length, 'día', 'días')}` : '', ...(list.length ? [
		wide(['Día', 'La de las 09:50 (oficial)', 'Red Eléctrica', 'OpenSTEF', 'Nuestro modelo anterior'], list.map((r) => [short(r.day) + (r.late ? ' (tarde, no cuenta)' : ''), mw(r.gridfc), mw(r['REE D+1']), mw(r.OpenSTEF), mw(r['modelo anterior'])])),
		text('Error medio en megavatios: cuanto más bajo, mejor. OpenSTEF es un programa abierto de previsión eléctrica que usamos como referencia.'),
	] : []));
	$('review').textContent = `Cada ${s.every} días se revisa si se comporta como en las pruebas con años anteriores.`;
}

function render() {
	numbers(); tabs(); dayBlocks(); scores();
	const age = (Date.now() - new Date(data.updated)) / 36e5;
	$('stale').hidden = age < STALE_HOURS;
	$('stale').textContent = `Estos datos no se actualizan desde el ${short(data.updated.slice(0, 10))} a las ${clock(data.updated)}. Algo ha fallado al calcularlos.`;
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
