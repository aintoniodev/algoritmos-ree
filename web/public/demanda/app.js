// Draws the page from /demanda/datos.json and asks for it again every few minutes.
// [key, name, class of its line].  Every thing has one name, the same everywhere.
const SERIES = [
	['real', 'Real', 'real'],
	['morning', 'Nosotros', 'morning'],
	['ree', 'Red Eléctrica', 'ree'],
	['midnight', 'Aspirante de medianoche', 'midnight'],
	['hour_before', 'Oficial de la próxima hora', 'hour_before'],
	['hour_before_r3', 'Aspirante de cada hora', 'x1'],
];
const MAIN = ['real', 'morning', 'ree'];
const OFFICIAL_DAY = 'Oficial del día siguiente';
const STATES = { bien: ['✓ va bien', 'ok'], vigilar: ['! por detrás', 'warn'], mal: ['✕ mal', 'bad'], pronto: ['pronto para decirlo', 'muted'] };
// Names of the products and rivals of tools/daily_report.py.
const PRODUCTS = { vispera: OFFICIAL_DAY, medianoche: 'Aspirante de medianoche', rich: 'Oficial de la próxima hora', r3: 'Aspirante de cada hora' };
const RIVALS = { 'REE D+1': 'Red Eléctrica', REE: 'Red Eléctrica', 'modelo anterior': 'nuestro modelo anterior', 'la de las 09:50': 'la oficial del día siguiente', rich: 'la oficial de la próxima hora' };
const UNSURE = 'aún no se sabe';
const STALE_HOURS = 3;
const $ = (id) => document.getElementById(id);
const mw = (v) => (v == null ? '–' : Math.round(v).toLocaleString('es-ES', { useGrouping: 'always' }));
const pct = (v) => (v == null ? '–' : `${Math.round(Math.abs(v) * 100)} %`);
const signed = (v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${mw(Math.abs(v))}`;
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const tz = { timeZone: 'Europe/Madrid' };
const clock = (iso) => new Date(iso).toLocaleTimeString('es-ES', { ...tz, hour: '2-digit', minute: '2-digit' });
const dayName = (d) => new Date(`${d}T12:00:00Z`).toLocaleDateString('es-ES', { ...tz, weekday: 'long', day: 'numeric', month: 'long' });
const day = (d) => new Date(`${d}T12:00:00Z`).toLocaleDateString('es-ES', { ...tz, day: 'numeric', month: 'long' });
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

const wide = (...args) => el('div', { className: 'scroll' }, table(...args));
const text = (t) => el('p', { className: 'muted small' }, t);
const plain = (t) => t.replace(/REE( D\+1)?/g, 'Red Eléctrica').replace(/\brich\b/g, 'la oficial').replace(/la de las 09:50/g, 'la oficial');
const less = (v) => (v == null ? '–' : Math.round(v * 100) === 0 ? 'lo mismo' : `un ${pct(v)} ${v > 0 ? 'menos' : 'más'}`);
const capital = (t) => t[0].toUpperCase() + t.slice(1);
const mean = (list) => list.reduce((a, v) => a + v, 0) / list.length;

// A bar with its name and its error; `max` is the longest bar of the group.
function row(name, value, max, className = '') {
	const bar = el('i');
	bar.style.setProperty('--v', value / max);
	return el('div', { className: `row ${className}` }, el('span', { className: 'n' }, name), el('div', { className: 'track' }, bar, el('b', {}, mw(value), el('small', {}, ' MW'))));
}

// Fills one of the folded blocks: a takeaway on the closed line, the detail inside.
function fill(id, takeaway, ...kids) {
	const d = $(id);
	d.hidden = !kids.length;
	d.querySelector('small').textContent = takeaway;
	d.lastElementChild.replaceChildren(...kids);
}

// The lines of the chosen day.  `names` writes each name next to its line; only for the three of MAIN.
function lines(box, keys, names) {
	const day = data.days[shown], hours = day.hours;
	const has = SERIES.filter(([k]) => keys.includes(k) && hours.some((h) => h[k] != null));
	const band = names && hours.every((h) => h.lo != null && h.hi != null);
	const values = hours.flatMap((h) => [...has.map(([k]) => h[k]), ...(band ? [h.lo, h.hi] : [])]).filter((v) => v != null);
	box.onpointermove = box.onpointerdown = box.onpointerleave = null;
	if (!values.length) { box.replaceChildren(el('p', { className: 'muted' }, 'Todavía no hay datos de este día.')); return false; }
	const w = box.clientWidth, h = box.clientHeight, left = 50, right = 8, top = 10, bottom = 26;
	const lo = Math.floor((Math.min(...values) - 300) / 4000) * 4000, hi = Math.ceil((Math.max(...values) + 900) / 2000) * 2000;
	const x = (i) => left + (i * (w - left - right)) / (hours.length - 1), y = (v) => top + ((hi - v) * (h - top - bottom)) / (hi - lo);
	const s = svg('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': `Demanda del ${dayName(day.day)}. Los valores están en «Los números de cada hora».` });
	for (let v = lo; v <= hi; v += 4000) {
		s.append(svg('line', { x1: left, x2: w - right, y1: y(v), y2: y(v), class: 'grid' }), svg('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end', class: 'axis' }, mw(v)));
	}
	hours.forEach((r, i) => { if (i % (w < 520 ? 6 : 3) === 0) s.append(svg('text', { x: x(i), y: h - 6, 'text-anchor': 'middle', class: 'axis' }, r.hour)); });
	if (band) {
		const edge = (k) => hours.map((r, i) => `${x(i).toFixed(1)} ${y(r[k]).toFixed(1)}`);
		s.append(svg('path', { d: `M${edge('hi').join('L')}L${edge('lo').reverse().join('L')}Z`, class: 'band80' }));
	}
	for (const [k, , cls] of [...has].reverse()) {
		let path = '', pen = false;
		hours.forEach((r, i) => { if (r[k] == null) pen = false; else { path += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(r[k]).toFixed(1)}`; pen = true; } });
		s.append(svg('path', { d: path, class: `l ${cls}` }));
	}
	if (names) nameLines(s, hours, has, x, y);
	const cross = svg('line', { y1: top, y2: h - bottom, class: 'cross', visibility: 'hidden' });
	const dots = svg('g');
	s.append(cross, dots);
	const tip = el('div', { className: 'tip', hidden: true });
	box.onpointermove = box.onpointerdown = (e) => {
		const i = Math.max(0, Math.min(hours.length - 1, Math.round(((e.clientX - box.getBoundingClientRect().left - left) * (hours.length - 1)) / (w - left - right))));
		cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
		const on = has.filter(([k]) => hours[i][k] != null);
		dots.replaceChildren(...on.map(([k, , cls]) => svg('circle', { cx: x(i), cy: y(hours[i][k]), r: 5, class: `d ${cls}` })));
		tip.replaceChildren(el('b', {}, hours[i].hour), ...on.map(([k, name]) => el('div', {}, el('span', {}, name), mw(hours[i][k]))), ...(band ? [el('div', {}, el('span', {}, 'Margen'), `${mw(hours[i].lo)} a ${mw(hours[i].hi)}`)] : []));
		tip.hidden = false;
		const t = tip.offsetWidth;
		tip.style.left = `${x(i) + t + 16 > w ? Math.max(0, x(i) - t - 12) : x(i) + 12}px`;
	};
	box.onpointerleave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.replaceChildren(); };
	box.replaceChildren(s, tip);
	return band;
}

// The two forecasts are named at the evening peak, one above and one below; what was measured, at noon or its last hour.
function nameLines(s, hours, has, x, y) {
	const find = (k) => has.find(([key]) => key === k);
	const above = (i, [k, name]) => s.append(svg('text', { x: x(i), y: y(hours[i].hi ?? hours[i][k]) - 12, 'text-anchor': 'middle', class: 'tag' }, name));
	const below = (i, [k, name, cls], anchor) => {
		const from = y(hours[i][k]), to = Math.max(from, y(hours[i].lo ?? hours[i][k])) + 62;
		s.append(svg('line', { x1: x(i), x2: x(i), y1: from, y2: to - 14, class: 'cross' }), svg('circle', { cx: x(i), cy: from, r: 5, class: `d ${cls}` }),
			svg('text', { x: x(i) + (anchor === 'end' ? 6 : 0), y: to, 'text-anchor': anchor, class: 'tag' }, name));
	};
	const evening = hours.findIndex((r) => r.hour === '20:00');
	const pair = ['morning', 'ree'].filter((k) => find(k) && hours[evening]?.[k] != null).sort((a, b) => hours[evening][b] - hours[evening][a]);
	if (pair[0]) above(evening, find(pair[0]));
	if (pair[1]) below(evening, find(pair[1]), 'middle');
	const last = hours.findLastIndex((r) => r.real != null);
	if (last >= 0) below(Math.min(last, 14), find('real'), last < 3 ? 'start' : 'end');
}

function chart() {
	const day = data.days[shown];
	const band = lines($('chart'), MAIN, true);
	$('chart-note').textContent = `${dayName(day.day)}. Megavatios (MW) de media en cada hora.` +
		(day.hours.some((r) => r.ree != null) ? '' : ' Falta la previsión de Red Eléctrica.') + (band ? ' Zona clara: nuestro margen, que promete contener 8 de cada 10 horas y está a prueba.' : '');
	if ($('line') && $('d-versions').open) lines($('line'), SERIES.map(([k]) => k), false);
}

// What each forecast said about the chosen day, oldest first, at its highest hour.
function versions() {
	const day = data.days[shown], hours = day.hours, name = ['ayer', 'hoy', 'mañana'][shown];
	const base = hours.every((h) => h.real != null) ? 'real' : 'morning';
	const top = hours.reduce((a, r) => (r[base] != null && (!a || r[base] > a[base]) ? r : a), null);
	const list = ['morning', 'midnight', 'hour_before', 'hour_before_r3', 'ree'].filter((k) => hours.some((h) => h[k] != null)).map((k) => SERIES.find((x) => x[0] === k));
	const same = hours.filter((r) => r.real != null && list.every(([k]) => r[k] != null));
	if (!top || !list.length) return fill('d-versions', '');
	const issued = (k) => {
		const at = day.issued?.[k];
		if (at) return `${short(new Date(at).toLocaleDateString('sv-SE', tz))}, ${clock(at)}`;
		return k.startsWith('hour_before') ? '10 min antes de cada hora' : '–';
	};
	const error = (k) => (same.length ? mean(same.map((r) => Math.abs(r.real - r[k]))) : null);
	const key = ([, label, cls]) => { const s = svg('svg', { width: 22, height: 4, 'aria-hidden': 'true' }); s.append(svg('line', { x1: 1, x2: 21, y1: 2, y2: 2, class: `l ${cls}` })); return el('li', {}, s, label); };
	fill('d-versions', `Qué decía cada una para ${name} a las ${top.hour}`,
		el('figure', { id: 'line' }), el('ul', { className: 'legend' }, ...SERIES.filter(([k]) => hours.some((h) => h[k] != null)).map(key)),
		wide(['Previsión', 'Publicada', `A las ${top.hour}, MW`, 'Fallo medio, MW'], [
			...list.map(([k, n]) => [k === 'morning' ? OFFICIAL_DAY : n, issued(k), mw(top[k]), mw(error(k))]),
			...(top.real != null ? [['Real', '–', mw(top.real), '–']] : []),
		]),
		text(`Las ${top.hour} es la hora más alta ${base === 'real' ? 'que se midió' : 'según nuestra previsión oficial'}. El fallo medio usa ${plural(same.length, 'hora', 'horas')}: las que ya están medidas y tienen todas las previsiones. La hora de publicación es la que quedó registrada en el repositorio público.`));
}

function numbersTable() {
	const hours = data.days[shown].hours;
	const part = (title, cols) => {
		const known = cols.filter(([k]) => hours.some((h) => h[k] != null));
		return known.some(([k]) => k !== 'real') ? [el('h3', {}, title), wide(['Hora', ...known.map(([, n]) => n)], hours.map((r) => [r.hour, ...known.map(([k]) => mw(r[k]))]))] : [];
	};
	fill('d-numbers', dayName(data.days[shown].day),
		...part('Para el día siguiente, MW', [['real', 'Real'], ['morning', 'Oficial'], ['midnight', 'Aspirante'], ['ree', 'Red Eléctrica']]),
		...part('Una hora antes, MW', [['real', 'Real'], ['hour_before', 'Oficial'], ['hour_before_r3', 'Aspirante']]),
		...part('Margen de la oficial del día siguiente, MW', [['lo', 'Desde'], ['hi', 'Hasta']]));
}
const dayBlocks = () => { versions(); numbersTable(); chart(); };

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
	$('soon-at').textContent = soon ? `previsto para las ${soon.hour}` : 'sin previsión reciente';
	const rows = data.days[2].hours.filter((r) => r.morning != null);
	const top = rows.reduce((a, r) => (!a || r.morning > a.morning ? r : a), null);
	$('peak').textContent = mw(top?.morning);
	$('peak-at').textContent = top ? `${short(data.days[2].day)}, previsto a las ${top.hour}` : 'sale cada día hacia las 09:55';
}

// The comparisons on the days of the published count.  Data written before the field `rule` existed only has the count
// that includes the day scored apart: it is shown as what it is, without the 30-day counter.
const counted = (p) => p.rule?.versus ?? p.versus;
const against = (p) => counted(p).find((x) => x.rival === p.rival && x.days);
const luck = (v, days, rule) => (v.verdict === UNSURE ? 'Todavía puede ser suerte' : 'Es más de lo que explica la suerte') + (days < rule ? `${v.verdict === UNSURE ? ':' : ', pero'} no hay ganador antes de ${rule} días.` : '.');

function headline(p) {
	const v = p && against(p);
	$('score').hidden = !v;
	if (!v) return;
	const max = Math.max(v.error, v.rival_error);
	$('t-score').textContent = `Por ahora fallamos ${less(v.skill)} que Red Eléctrica`;
	$('score-note').textContent = `Fallo medio al predecir el día siguiente, en ${plural(v.days, 'día', 'días')}. Más corto es mejor.`;
	$('duel').replaceChildren(row('Nosotros', v.error, max, 'us'), row('Red Eléctrica', v.rival_error, max, 'ree'));
	const ticks = $('ticks'), n = Math.min(v.days, p.rule_days);
	ticks.hidden = !p.rule;
	ticks.setAttribute('aria-label', `${n} de ${p.rule_days} días`);
	ticks.replaceChildren(...Array.from({ length: p.rule_days }, (_, i) => el('i', { className: i < n ? 'on' : '' })));
	$('wait').replaceChildren(...(p.rule ? [el('b', {}, `${n} de ${p.rule_days} días. `)] : []), luck(v, v.days, p.rule_days));
}

// Makes the marks of a chart readable by touch and keyboard: one stop of the tab key, then the arrows.
function pickable(box, s, hits, start, show, chosen = () => {}) {
	const pick = (i) => {
		show(i);
		hits.forEach((e, j) => { e.classList.toggle('on', j === i); e.setAttribute('tabindex', j === i ? 0 : -1); e.setAttribute('aria-pressed', String(j === i)); });
	};
	hits.forEach((e, i) => {
		e.onpointerenter = e.onclick = e.onfocus = () => { chosen(i); pick(i); };
		e.onkeydown = (ev) => {
			const to = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: hits.length - 1 }[ev.key];
			if (to == null) return;
			ev.preventDefault();
			hits[Math.max(0, Math.min(hits.length - 1, to))].focus();
		};
	});
	s.append(...hits);
	const focused = box.contains(document.activeElement);
	box.replaceChildren(s);
	pick(start);
	if (focused) hits[start].focus();
}

let picked = null; // the day the reader chose; without one, the last that counts
// One bar per day with the difference itself: up when we missed by less.
function history(p) {
	const rows = (p?.by_day ?? []).map((r) => ({ day: r.day, ours: r.gridfc, ree: r[p.rival], out: r.late || r.day === p.rule?.apart?.day, gain: r.gridfc == null || r[p.rival] == null ? null : r[p.rival] - r.gridfc }));
	const known = rows.filter((r) => r.gain != null), valid = known.filter((r) => !r.out);
	$('aciertos').hidden = !known.length;
	if (!known.length) return;
	const wins = valid.filter((r) => r.gain > 0).length, all = against(p)?.days ?? 0;
	$('t-hist').textContent = valid.length ? `Fallamos menos ${wins} de ${all > valid.length ? `los últimos ${plural(valid.length, 'día', 'días')}` : plural(valid.length, 'día', 'días')}` : 'Quién falló menos cada día';
	const box = $('hist'), w = box.clientWidth, phone = w < 520, list = rows.slice(phone ? -14 : -30), n = list.length, numbered = n <= 10;
	const gains = list.map((r) => r.gain ?? 0), up = Math.max(...gains, 1), down = Math.max(...gains.map((v) => -v), 1);
	const h = phone ? 290 : 320, top = 46, bottom = 66, k = (h - top - bottom) / (up + down), zero = top + up * k, step = w / n, bar = Math.min(phone ? 24 : 44, step * 0.66);
	const s = svg('svg', { viewBox: `0 0 ${w} ${h}`, height: h, role: 'group', 'aria-label': 'Diferencia de fallo de cada día. Muévete con las flechas.' });
	s.append(svg('text', { x: 0, y: 14, class: 'side' }, '▲ Fallamos menos nosotros'), svg('text', { x: 0, y: h - 26, class: 'side' }, '▼ Falló menos Red Eléctrica'));
	const every = Math.ceil(n / (phone ? 9 : 15));
	list.forEach((r, i) => {
		const cx = step * (i + 0.5), sign = r.gain > 0 ? 1 : -1;
		if (r.gain != null) {
			const size = Math.max(2, Math.abs(r.gain) * k), end = zero - sign * size, q = Math.min(4, size, bar / 2), a = cx - bar / 2, b = cx + bar / 2;
			s.append(svg('path', { d: `M${a} ${zero}V${end + sign * q}Q${a} ${end} ${a + q} ${end}H${b - q}Q${b} ${end} ${b} ${end + sign * q}V${zero}Z`, class: r.out ? 'late' : sign > 0 ? 'win' : 'lose' }));
			if (numbered) s.append(svg('text', { x: cx, y: sign > 0 ? end - 7 : end + 17, 'text-anchor': 'middle', class: r.out ? 'val off' : 'val' }, mw(Math.abs(r.gain))));
		}
		if ((n - 1 - i) % every === 0) s.append(svg('text', { x: cx, y: h - 4, 'text-anchor': 'middle', class: 'axis' }, phone ? String(Number(r.day.slice(8))) : short(r.day)));
	});
	s.append(svg('line', { x1: 0, x2: w, y1: zero, y2: zero, class: 'zero' }));
	const why = (r) => (r.day === p.rule?.apart?.day ? ` Salió ${p.rule.apart.late_s} segundos tarde, no cuenta.` : r.out ? ' Salió tarde, no cuenta.' : '');
	const hits = list.map((r, i) => svg('rect', { x: step * i, y: 20, width: step, height: h - 64, rx: 6, class: 'hit', role: 'button', 'aria-label': `${short(r.day)}: nosotros ${mw(r.ours)} MW, Red Eléctrica ${mw(r.ree)} MW.${why(r)}` }));
	const show = (i) => {
		const r = list[i];
		$('read').replaceChildren(el('b', {}, `${short(r.day)}: `), (r.gain == null ? `nosotros fallamos ${mw(r.ours)} MW; falta el dato de Red Eléctrica.` : `nosotros fallamos ${mw(r.ours)} MW y Red Eléctrica ${mw(r.ree)} MW.`) + why(r));
	};
	const was = list.findIndex((r) => r.day === picked), start = was >= 0 ? was : Math.max(0, list.findLastIndex((r) => r.gain != null && !r.out));
	pickable(box, s, hits, start, show, (i) => { picked = list[i].day; });
	const apart = p.rule?.apart, full = p.versus.find((x) => x.rival === p.rival);
	$('hist-note').textContent = `Diferencia en MW.${n < rows.length ? ` Se ven los últimos ${n} días.` : ''}${list.some((r) => r.out) ? ' Barra hueca: nuestra previsión salió tarde y ese día no cuenta.' : ''}` +
		(apart && full?.days ? ` El ${day(apart.day)} salió ${apart.late_s} segundos tarde. Si contara, serían ${full.days} días: ${mw(full.error)} MW nosotros y ${mw(full.rival_error)} MW Red Eléctrica (${less(full.skill)}).` : '') +
		(p.rule ? '' : ` ${p.notes.map(plain).join(' ')}`);
}

// The error against how early the forecast is issued.  The two of the eve cover a whole day, so their lead time changes
// with the hour: the axis names when each one is issued and is not a scale of hours.
const LEADS = {
	morning: { x: 0, tick: '09:50', name: 'La oficial de las 09:50 de la víspera' },
	ree: { x: 0.85, name: 'La previsión de Red Eléctrica del día anterior' },
	midnight: { x: 1.7, tick: '23:50', name: 'La aspirante de medianoche' },
	...Object.fromEntries([6, 5, 4, 3, 2, 1].map((h) => [`h${h}`, { x: 8.9 - h, tick: `${h} h`, name: `La oficial de ${plural(h, 'hora', 'horas')} antes` }])),
};
let lead = 'h1'; // the chosen point

function leadWords(c) {
	const p = c.points, first = p[0].error, last = p.at(-1).error, lower = (t) => t[0].toLowerCase() + t.slice(1);
	const worse = p.flatMap((q, i) => (i && q.error >= p[i - 1].error ? [[q, p[i - 1]]] : []));
	$('t-lead').textContent = last >= first ? 'Predecir más cerca no nos ha hecho fallar menos' : worse.length ? 'De cerca fallamos menos, aunque no en cada paso' : 'Cuanto más cerca, menos fallamos';
	$('lead-say').textContent = `Por ahora fallamos ${mw(first)} MW al predecir la víspera y ${mw(last)} una hora antes: ${less(1 - last / first).replace(' %', '\u00a0%')}.` +
		worse.map(([q, before]) => ` ${LEADS[q.key].name} no mejora a ${lower(LEADS[before.key].name)}.`).join('');
	const even = c.per_hour[0] * 2 >= c.per_hour[1];
	$('lead-note').replaceChildren(el('p', {}, `${c.days < 30 ? 'Son pocos datos' : 'Datos'}: ${plural(c.hours, 'hora', 'horas')} de ${plural(c.days, 'día', 'días')}, del ${day(c.from)} al ${day(c.to)}. Todos los puntos usan esas mismas horas${even ? ', repartidas por todo el día' : '; unas horas del día pesan más que otras'}. Por eso las cifras pueden variar algo frente a las de arriba. ` +
		`La aspirante sigue a prueba${c.rehearsal_days ? ` (${plural(c.rehearsal_days, 'día es', 'días son')} de ensayo)` : ''} y no hay ganador antes de 30 días.`), el('p', {}, 'Las dos previsiones de la víspera cubren el día entero: la de las 09:50 se adelanta entre 14 y 38 horas; la de medianoche, entre 0 y 24. ' +
		(c.ree == null ? 'Falta la previsión del día anterior de Red Eléctrica en alguna de esas horas, así que no sale. ' : 'La de Red Eléctrica sale después de la nuestra de las 09:50. ') +
		`La suya para las próximas horas coincide en ${c.ree_hourly} de las ${c.hours}: se compara aparte, en «De una a seis horas antes».`));
}

function leadChart(c) {
	$('antelacion').hidden = !c;
	if (!c) return;
	leadWords(c);
	const box = $('lead'), w = box.clientWidth, h = w < 520 ? 300 : 340, left = 28, right = 22, top = 44, bottom = 56;
	const ours = c.points, list = [...ours, ...(c.ree == null ? [] : [{ key: 'ree', error: c.ree }])].sort((a, b) => LEADS[a.key].x - LEADS[b.key].x);
	const max = Math.max(...list.map((p) => p.error)), base = h - bottom;
	const x = (k) => left + (LEADS[k].x * (w - left - right)) / LEADS.h1.x, y = (v) => base - (v * (base - top)) / max;
	const s = svg('svg', { viewBox: `0 0 ${w} ${h}`, height: h, role: 'group', 'aria-label': 'Fallo medio según cuándo sale la previsión. Muévete con las flechas.' });
	s.append(svg('line', { x1: 0, x2: w, y1: base, y2: base, class: 'zero' }));
	for (const [a, b, name] of [['morning', 'midnight', 'La víspera'], ['h6', 'h1', 'Antes de cada hora']]) {
		s.append(svg('line', { x1: x(a) - 14, x2: x(b) + 14, y1: h - 24, y2: h - 24, class: 'grid' }), svg('text', { x: (x(a) + x(b)) / 2, y: h - 7, 'text-anchor': 'middle', class: 'side' }, name));
	}
	ours.slice(1).forEach((p, i) => {
		const trial = [p.key, ours[i].key].includes('midnight');
		s.append(svg('line', { x1: x(ours[i].key), y1: y(ours[i].error), x2: x(p.key), y2: y(p.error), class: trial ? 'l morning try' : 'l morning' }));
	});
	const tag = (k, dx, dy, name, anchor, cls) => s.append(svg('text', { x: x(k) + dx, y: y(list.find((p) => p.key === k).error) + dy, 'text-anchor': anchor, class: cls }, name));
	for (const { key: k, error } of list) {
		const cx = x(k), cy = y(error);
		if (LEADS[k].tick) s.append(svg('text', { x: cx, y: base + 20, 'text-anchor': 'middle', class: 'axis' }, LEADS[k].tick));
		s.append(k === 'ree' ? svg('path', { d: `M${cx} ${cy - 7}l7 7l-7 7l-7 -7Z`, class: 'd ree' }) : svg('circle', { cx, cy, r: 6, class: k === 'midnight' ? 'd midnight' : 'd morning' }));
	}
	const over = c.ree != null && c.ree >= ours[0].error; // REE's name goes on the free side of the line
	for (const { key: k, error } of ours) k === 'morning' && over ? tag(k, 6, 22, mw(error), 'end', 'val') : tag(k, -4, -11, mw(error), 'start', 'val');
	if (over || c.ree == null) tag('midnight', 8, 22, 'Aspirante', 'end', 'tag');
	else tag('midnight', -4, -27, 'Aspirante', 'start', 'tag'); // REE's point is below
	tag('h4', 8, 24, 'Nosotros', 'end', 'tag');
	if (c.ree != null) { tag('ree', 0, over ? -13 : 22, mw(c.ree), 'middle', 'val'); tag('ree', 0, over ? -29 : 38, 'Red Eléctrica', 'middle', 'tag'); }
	const edge = (i) => (i <= 0 ? 0 : i >= list.length ? w : (x(list[i - 1].key) + x(list[i].key)) / 2);
	const hits = list.map((p, i) => svg('rect', { x: edge(i), y: 0, width: edge(i + 1) - edge(i), height: base + 26, rx: 6, class: 'hit', role: 'button', 'aria-label': `${LEADS[p.key].name}: ${mw(p.error)} MW de fallo medio.` }));
	const show = (i) => $('lead-read').replaceChildren(el('b', {}, `${LEADS[list[i].key].name}: `), `${mw(list[i].error)} MW de fallo medio.`);
	pickable(box, s, hits, Math.max(0, list.findIndex((p) => p.key === lead)), show, (i) => { lead = list[i].key; });
}

// Every rival scored on exactly the same days as the headline.
function ranking(p) {
	const v = p && against(p), same = v ? counted(p).filter((x) => x.days === v.days) : [];
	$('all').hidden = same.length < 2;
	if ($('all').hidden) return;
	const list = [['Nosotros', v.error, 'us'], ...same.map((x) => [capital(RIVALS[x.rival] ?? x.rival), x.rival_error, x.rival === p.rival ? 'ree' : ''])].sort((a, b) => a[1] - b[1]);
	$('rank').replaceChildren(...list.map(([n, e, c]) => row(n, e, list.at(-1)[1], c)));
	$('all-note').textContent = `Fallo medio en ${plural(v.days, 'día', 'días')}.${same.every((x) => x.verdict === UNSURE) ? ' Ninguna diferencia con nosotros es segura todavía.' : ''} OpenSTEF es un programa abierto de previsión eléctrica que usamos como referencia.`;
}

function cards(of) {
	const all = Object.keys(PRODUCTS).map(of).filter((p) => p && against(p));
	const max = Math.max(...all.flatMap((p) => [against(p).error, against(p).rival_error]));
	const late = (p) => p.issued - p.on_time;
	const card = (key, title, about, names, foot) => {
		const p = of(key), v = p && against(p);
		if (!v) return [];
		const progress = key === 'vispera' ? (p.rule ? `${Math.min(v.days, p.rule_days)} de ${p.rule_days} días.` : `Media de ${plural(v.days, 'día', 'días')}.`) : `${Math.min(p.counted, p.rule_days)} de ${p.rule_days} días.`;
		return [el('article', { className: names[0] === 'Aspirante' ? 'card trial' : 'card' }, el('h3', {}, title), el('p', {}, about),
			row(names[0], v.error, max, 'us'), row(names[1], v.rival_error, max, names[1] === 'Oficial' ? '' : 'ree'),
			el('p', { className: 'say' }, `Por ahora falla ${less(v.skill)}. ${luck(v, key === 'vispera' ? v.days : p.counted, p.rule_days)}`), el('p', { className: 'foot' }, `${progress} ${foot(p, v)}`))];
	};
	$('official').replaceChildren(
		...card('vispera', '¿Cuánto se gastará mañana?', 'Oficial. Sale cada mañana a las 09:50 con las 24 horas del día siguiente.', ['Nosotros', 'Red Eléctrica'], (p) => (late(p) ? `Su punto débil: ${late(p)} de ${p.issued} salieron tarde.` : 'Todas salieron a tiempo.')),
		...card('rich', '¿Cuánto se gastará en la próxima hora?', 'Oficial. Se corrige cada hora con lo que se acaba de medir.', ['Nosotros', 'Red Eléctrica'], (p, v) => `La media usa los ${plural(v.days, 'día', 'días')} con previsión de las dos.`));
	$('trial').replaceChildren(
		...card('medianoche', PRODUCTS.medianoche, 'Para el día siguiente. Sale a las 23:50, con 14 horas más de datos.', ['Aspirante', 'Oficial'], (p, v) => `La media usa ${plural(v.days, 'día', 'días')}${v.days > p.counted ? ', incluidos los de ensayo' : ''}.`),
		...card('r3', PRODUCTS.r3, 'Para la próxima hora. Otra forma de corregir sobre la marcha.', ['Aspirante', 'Oficial'], (p, v) => `La media usa ${plural(v.days, 'día', 'días')}${v.days > p.counted ? ', incluidos los de ensayo' : ''}.`));
	$('trials').hidden = !$('trial').childElementCount;
}

function details(of) {
	const all = Object.keys(PRODUCTS).map(of).filter(Boolean), v = of('vispera');
	const out = (d) => d === v?.rule?.apart?.day;
	const peaks = v?.peak ?? [], valid = peaks.filter((r) => !out(r.day));
	const hits = (k) => valid.filter((r) => r[`${k}_hour`] === r.real_hour).length;
	const miss = (k) => mean(valid.map((r) => Math.abs(r[k] - r.real)));
	const name = (d) => short(d) + (out(d) ? ' (tarde)' : '');
	const hour = (r, k) => `${r[`${k}_hour`] === r.real_hour ? '✓ ' : ''}${r[`${k}_hour`]}`;
	fill('d-peak', valid.length ? `La acertamos ${hits('ours')} de ${plural(valid.length, 'día', 'días')}; Red Eléctrica, ${hits('ree')}` : '', ...(valid.length ? [
		text(`Es la hora que obliga a tener más centrales listas. De media fallamos su tamaño por ${mw(miss('ours'))} MW y Red Eléctrica por ${mw(miss('ree'))} MW. Salen los días que tienen las dos previsiones${peaks.length > valid.length ? '; el que salió tarde no cuenta' : ''}.`),
		wide(['Día', 'Hora real', 'Nosotros', 'Red Eléctrica'], [...peaks].reverse().map((r) => [name(r.day), r.real_hour, hour(r, 'ours'), hour(r, 'ree')])),
		el('h3', {}, 'Cuánto se falló en el tamaño, MW'),
		wide(['Día', 'Pico real', 'Nosotros', 'Red Eléctrica'], [...peaks].reverse().map((r) => [name(r.day), mw(r.real), signed(r.ours - r.real), signed(r.ree - r.real)])),
	] : []));

	const b = v?.band;
	const meter = () => {
		const bar = el('i'), mark = el('span', {}, el('b', {}, `Promete ${pct(b.promised)}`));
		bar.style.width = `${b.tests.hit * 100}%`; mark.style.left = `${b.promised * 100}%`;
		return el('div', { className: 'meter', role: 'img', 'aria-label': `En las pruebas contuvo el ${pct(b.tests.hit)}; promete el ${pct(b.promised)}.` }, bar, mark);
	};
	fill('d-band', b ? `Promete el ${pct(b.promised)} de las horas; en las pruebas contuvo el ${pct(b.tests.hit)}` : '', ...(b ? [
		meter(),
		text(`Un margen bueno cumple lo que promete y además es estrecho. Este sale de los errores de las pruebas de 2021 a 2026, con una anchura para cada hora del día. En años que no había visto contuvo el ${pct(b.tests.hit)} de ${mw(b.tests.hours)} horas: algo menos de lo prometido. Mide ${mw(b.tests.width)} MW de media. Está a prueba.`),
		text(b.hours ? `En vivo, desde el ${day(b.from)}: contiene el ${pct(b.hit)} de ${mw(b.hours)} horas y mide ${mw(b.width)} MW de media.` : `En vivo se empieza a contar el ${day(b.from)}: van 0 horas medidas.`),
	] : []));

	const rich = of('rich')?.by_horizon ?? [], r3 = of('r3')?.by_horizon ?? [], longest = Math.max(...rich.map((r) => r.rival));
	const steps = (list, a, c) => wide(['Horas antes', a, c, 'Falla', 'Horas medidas'], list.map((r) => [String(r.h), mw(r.gridfc), mw(r.rival), less(1 - r.gridfc / r.rival).replace('un ', ''), mw(r.hours)]));
	fill('d-horizon', rich.length ? `Nuestro fallo va de ${mw(rich[0].gridfc)} MW a ${plural(rich[0].h, 'hora', 'horas')} a ${mw(rich.at(-1).gridfc)} a ${plural(rich.at(-1).h, 'hora', 'horas')}` : '', ...(rich.length || r3.length ? [
		...rich.flatMap((r) => [el('h3', {}, `${plural(r.h, 'hora', 'horas')} antes`), row('Nosotros', r.gridfc, longest, 'us'), row('Red Eléctrica', r.rival, longest, 'ree')]),
		...(rich.length ? [el('h3', {}, 'La oficial, en números, MW'), steps(rich, 'Nosotros', 'Red Eléctrica')] : []),
		...(r3.length ? [el('h3', {}, 'La aspirante, frente a la oficial, MW'), steps(r3, 'Aspirante', 'Oficial')] : []),
		text('Cada tabla usa las horas que tienen sus dos previsiones, así que la oficial puede salir con cifras algo distintas en una y en otra.'),
	] : []));

	const pairs = all.flatMap((p) => counted(p).filter((x) => x.days).map((x) => [p, x]));
	fill('d-versus', pairs.length ? `${plural(pairs.length, 'pareja', 'parejas')}, cada una en los días que tienen las dos` : '', ...(pairs.length ? [
		...pairs.flatMap(([p, x]) => [
			el('h3', {}, `${PRODUCTS[p.key]} frente a ${RIVALS[x.rival] ?? x.rival}`),
			text(`${mw(x.error)} MW frente a ${mw(x.rival_error)} MW: falla ${less(x.skill)}, en ${plural(x.days, 'día', 'días')}. ${x.margin ? `Ventaja diaria entre ${signed(x.margin[0])} y ${signed(x.margin[1])} MW` : 'Faltan días para dar un margen'}: ${x.verdict}.`),
		]),
		text('No entran los días en que la primera salió tarde. La ventaja es cuánto menos falla cada día, con un 95 % de confianza que vale aunque se mire a diario: mientras incluya el cero, puede ser suerte.'),
	] : []));
	fill('d-rule', all.length ? `Cuántas salieron a tiempo y qué dice la revisión de cada ${data.scores.every} días` : '', ...all.flatMap((p) => {
		const [word, cls] = STATES[p.state] ?? ['', ''];
		const notes = (p.rule?.notes ?? p.notes).map(plain);
		return [el('h3', {}, PRODUCTS[p.key]),
			el('p', { className: 'small' }, `${Math.min(p.counted, p.rule_days)} de ${p.rule_days} días que cuentan. ${mw(p.on_time)} de ${mw(p.issued)} a tiempo. Revisión: `, el('b', { className: cls }, word), ` (${plain(p.why)}).`),
			...notes.map(text)];
	}));

	const list = [...(v?.by_day ?? [])].reverse().slice(0, 30);
	fill('d-days', list.length ? `Fallo medio de cada previsión en los últimos ${plural(list.length, 'día', 'días')}` : '', ...(list.length ? [
		wide(['Día', 'Nosotros', 'Red Eléctrica', 'Open\u200bSTEF', 'Modelo anterior'], list.map((r) => [short(r.day) + (r.late || out(r.day) ? ' (tarde)' : ''), mw(r.gridfc), mw(r['REE D+1']), mw(r.OpenSTEF), mw(r['modelo anterior'])])),
		text('En MW: cuanto más bajo, mejor. Los días marcados «tarde» no cuentan.'),
	] : []));
	$('review').textContent = `Cada ${data.scores.every} días se revisa si se comporta como en las pruebas con años anteriores.`;
}

function scores() {
	const s = data.scores;
	if (!s) return;
	const of = (k) => s.products.find((p) => p.key === k && p.versus), v = of('vispera');
	headline(v); history(v); leadChart(s.by_lead); ranking(v); cards(of); details(of);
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
$('d-versions').addEventListener('toggle', () => data && chart());
// What depends on the width.
function redraw() {
	if (!data) return;
	chart();
	history(data.scores?.products.find((p) => p.key === 'vispera' && p.versus));
	leadChart(data.scores?.by_lead);
}
let timer;
addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(redraw, 150); });
