// Draws the page from /precio/datos.json (written by tools/omie_web.py) and asks for it again every few minutes.
// Every thing has one name, the same everywhere.  v1 is the official forecast; the others are on trial.
const NAMES = { v1: 'Oficial v1', v4: 'Aspirante v4', v3: 'Aspirante v3', v2: 'Aspirante v2', dnn: 'DNN', lear: 'LEAR', omip: 'OMIP', copia: 'Copiar la semana pasada' };
const ORDER = Object.keys(NAMES);
const OURS = ['v1', 'v4', 'v3', 'v2'];
// PREREG-precio.md measures the official forecast against the better of these two, which has to be beaten by GOAL.
const REFERENCES = ['dnn', 'lear'];
const GOAL = 0.1, GOAL_SAVING = 0.4, PROMISED = 0.8;
const SCORE = 'https://github.com/aintoniodev/algoritmos-ree/blob/live/omie/live/omie/SCORE.md';
const KINDS = { dnn: 'la red neuronal DNN', lear: 'el método estadístico LEAR' };
const TRIALS = {
	v4: 'Como la v3, con varios modelos del tiempo y una previsión propia de viento, sol y demanda.',
	v3: 'Tiene en cuenta también el tiempo que hizo los días pasados y añade árboles de decisión.',
	v2: 'Como la oficial, pero los futuros pesan distinto en cada hora y se corrigen los fallos repetidos.',
};
// Class of each line, shared with /demanda.
const LINE = { real: 'real', v1: 'morning', v4: 'midnight', omip: 'ree', v2: 'hour_before', v3: 'x1', lear: 'x2', dnn: 'x3', copia: 'x4' };
const STALE_HOURS = 6;
const $ = (id) => document.getElementById(id);
const tz = { timeZone: 'Europe/Madrid' };
const digits = (n) => (v) => (v == null ? '–' : v.toLocaleString('es-ES', { minimumFractionDigits: n, maximumFractionDigits: n }).replace('-', '−'));
const eur = digits(1), two = digits(2);
const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)} %`.replace('-', '−'));
const clock = (iso) => new Date(iso).toLocaleTimeString('es-ES', { ...tz, hour: '2-digit', minute: '2-digit' });
const day = (d, opts) => new Date(`${d}T12:00:00Z`).toLocaleDateString('es-ES', { ...tz, ...opts });
const short = (d) => day(d, { day: 'numeric', month: 'short' });
const weekday = (d) => day(d, { weekday: 'short', day: 'numeric' });
const longDay = (d) => day(d, { weekday: 'long', day: 'numeric' });
const span = (w) => `${short(w.dias[0])} – ${short(w.dias.at(-1))}`;
const weeks = (n) => `${n} ${n === 1 ? 'semana' : 'semanas'}`;
const mean = (list) => list.reduce((a, v) => a + v, 0) / list.length;
// How much less the first error is than the second, in words.
const less = (v) => (Math.round(v * 100) === 0 ? 'lo mismo' : `un ${pct(Math.abs(v))} ${v > 0 ? 'menos' : 'más'}`);
let data = null;
let chosen = null; // the week the reader chose; without one, the newest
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
const text = (...kids) => el('p', { className: 'muted small' }, ...kids);
const title = (t) => el('h3', {}, t);
const week = () => data.semanas.find((w) => w.emision === chosen) ?? data.semanas[0];
const present = (models) => ORDER.filter((k) => models[k]);
// The cells of a column. The best one is marked with a tick, not only with colour; `better` is null for no mark.
function column(values, show = eur, better = Math.min) {
	const known = values.filter((v) => v != null);
	const best = better && known.length > 1 ? better(...known) : null;
	return values.map((v) => (v != null && v === best ? el('td', { className: 'best' }, `✓ ${show(v)}`) : el('td', {}, show(v))));
}
// One row per model from a list of columns.
const byModel = (models, head, columns) => table(['Previsión', ...head], models.map((k, i) => [NAMES[k], ...columns.map((c) => c[i])]));

// Two forecasts on the closed weeks that both have, so starting late neither helps nor hurts.
function versus(a, b, key = 'mae') {
	const shared = data.semanas.filter((w) => w.completa && w.modelos[a]?.[key] != null && w.modelos[b]?.[key] != null);
	if (!shared.length) return null;
	const [ours, theirs] = [a, b].map((k) => mean(shared.map((w) => w.modelos[k][key])));
	return { ours, theirs, less: 1 - ours / theirs, weeks: shared.length };
}
// The rival of the written rule: the better of LEAR and DNN so far.
const reference = (a) => REFERENCES.filter((k) => versus(a, k)).sort((x, y) => versus(a, y).ours / versus(a, y).theirs - versus(a, x).ours / versus(a, x).theirs).at(0);
const wait = (n) => (n < data.resumen.minimo ? `Todavía puede ser suerte: no hay ganador antes de ${data.resumen.minimo} semanas.` : 'Ya hay semanas suficientes: decide la regla escrita.');

// A bar with its name and its value; `max` is the longest bar of the group.
function row(name, value, max, className = '', label = null) {
	const bar = el('i');
	bar.style.setProperty('--v', max ? value / max : 0);
	return el('div', { className: `row ${className}` }, el('span', { className: 'n' }, name), el('div', { className: 'track' }, bar, el('b', {}, label ?? eur(value))));
}
// Fills one of the folded blocks: a takeaway on the closed line, the detail inside.
function fill(id, takeaway, ...kids) {
	const d = $(id);
	d.hidden = !kids.length;
	d.querySelector('small').textContent = takeaway;
	d.lastElementChild.replaceChildren(...kids);
}

// The lines `keys` of the chosen week and, if asked, the 80% band of one model.  `names` writes each name next to its line.
function lines(box, keys, bandOf, names) {
	const w = week(), n = w.horas_utc.length;
	const series = keys.map((k) => {
		const m = k === 'real' ? w.real : w.modelos[k];
		return m && { name: k === 'real' ? 'Real' : NAMES[k], cls: k === (reference('v1') ?? 'dnn') && names ? 'ree' : LINE[k], values: m.horas ?? Array(n).fill(m.media) };
	}).filter((s) => s?.values.some((v) => v != null));
	const { lo80 = [], hi80 = [] } = w.modelos[bandOf] ?? {};
	box.onpointermove = box.onpointerdown = box.onpointerleave = null;
	if (!series.length) { box.replaceChildren(el('p', { className: 'muted' }, 'Elige alguna línea.')); return; }
	const all = [...series.flatMap((s) => s.values), ...lo80, ...hi80].filter((v) => v != null);
	const W = box.clientWidth, H = box.clientHeight, left = 36, right = 8, top = 10, bottom = 26;
	const lo = Math.floor(Math.min(0, ...all) / 50) * 50, hi = Math.ceil((Math.max(...all) + (names ? 25 : 0)) / 50) * 50;
	const x = (i) => left + (i * (W - left - right)) / (n - 1), y = (v) => top + ((hi - v) * (H - top - bottom)) / (hi - lo);
	const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Precio de la semana del ${short(w.dias[0])}. Las medias de cada día están en «La media de cada día».` });
	for (let v = lo; v <= hi; v += hi - lo > 250 ? 100 : 50) {
		s.append(svg('line', { x1: left, x2: W - right, y1: y(v), y2: y(v), class: 'grid' }), svg('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end', class: 'axis' }, String(v).replace('-', '−')));
	}
	const localDay = w.horas_utc.map((t) => new Date(t).toLocaleDateString('sv-SE', tz));
	for (const d of w.dias) {
		const i = localDay.indexOf(d);
		if (i) s.append(svg('line', { x1: x(i), x2: x(i), y1: top, y2: H - bottom, class: 'grid' }));
		s.append(svg('text', { x: x(i + 12), y: H - 6, 'text-anchor': 'middle', class: 'axis' }, W < 520 ? day(d, { weekday: 'short' }) : weekday(d)));
	}
	if (lo80.length) {
		const pt = (v, i) => `${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
		s.append(svg('path', { d: `M${hi80.map(pt).join('L')}L${lo80.map(pt).reverse().join('L')}Z`, class: `band ${LINE[bandOf]}` }));
	}
	for (const { cls, values } of [...series].reverse()) {
		let path = '', pen = false;
		values.forEach((v, i) => { if (v == null) pen = false; else { path += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`; pen = true; } });
		s.append(svg('path', { d: path, class: `l ${cls}` }));
	}
	if (names) nameLines(s, series, x, y, { left, right: W - right, top, bottom: H - bottom });
	const cross = svg('line', { y1: top, y2: H - bottom, class: 'cross', visibility: 'hidden' });
	const dots = svg('g');
	s.append(cross, dots);
	const tip = el('div', { className: 'tip', hidden: true });
	box.onpointermove = box.onpointerdown = (e) => {
		const i = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - box.getBoundingClientRect().left - left) * (n - 1)) / (W - left - right))));
		cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
		const on = series.filter((r) => r.values[i] != null);
		dots.replaceChildren(...on.map((r) => svg('circle', { cx: x(i), cy: y(r.values[i]), r: 5, class: `d ${r.cls}` })));
		tip.replaceChildren(el('b', {}, `${weekday(localDay[i])}, ${clock(w.horas_utc[i])}`), ...on.map((r) => el('div', {}, el('span', {}, r.name), eur(r.values[i]))),
			...(lo80.length ? [el('div', {}, el('span', {}, 'Margen'), `${eur(lo80[i])} a ${eur(hi80[i])}`)] : []));
		tip.hidden = false;
		const t = tip.offsetWidth;
		tip.style.left = `${x(i) + t + 16 > W ? Math.max(0, x(i) - t - 12) : x(i) + 12}px`;
	};
	box.onpointerleave = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); dots.replaceChildren(); };
	box.replaceChildren(s, tip);
}

// Writes each name in a gap free of lines, close to its own line and where that line is far from the others.  A piece of
// the line goes before the name, because on a phone another line can pass just as close.
function nameLines(s, series, x, y, area) {
	const placed = [];
	for (const r of series) {
		const half = r.name.length * 3.9 + 13;
		let best = null;
		r.values.forEach((v, i) => {
			if (v == null || x(i) - half < area.left || x(i) + half > area.right) return;
			const apart = Math.min(...series.filter((o) => o !== r && o.values[i] != null).map((o) => Math.abs(y(o.values[i]) - y(v))), 60);
			// The last choice is the free strip over all the lines, so that no line is left without its name.
			for (const sign of [-1, 1]) for (const off of [16, 30, 46, 64, ...(sign < 0 ? [y(v) - area.top - 1] : [])]) {
				const mid = y(v) + sign * off, box = { l: x(i) - half, r: x(i) + half, t: mid - 9, b: mid + 9 };
				if (box.t < area.top - 8 || box.b > area.bottom) continue;
				if (placed.some((p) => p.l < box.r && box.l < p.r && p.t < box.b + 4 && box.t < p.b + 4)) continue;
				// Each stretch of line between two hours must stay out of the box, not only its ends.
				const crosses = (o, t, b) => o.values.some((a, j) => {
					const c = o.values[j + 1] ?? a;
					return a != null && x(j + 1) > box.l && x(j) < box.r && Math.min(y(a), y(c)) < b && Math.max(y(a), y(c)) > t;
				});
				// Another line between the name and its own would take the name for itself: only if there is no other place.
				const taken = series.some((o) => o !== r && crosses(o, Math.min(box.t, y(v)), Math.max(box.b, y(v))));
				const score = apart - off * 1.2 - (taken ? 200 : 0);
				if (!series.some((o) => crosses(o, box.t, box.b)) && (!best || score > best.score)) best = { score, i, v, mid, off, sign, box };
			}
		});
		if (!best) continue;
		placed.push(best.box);
		if (best.off > 16) s.append(svg('line', { x1: x(best.i), x2: x(best.i), y1: y(best.v), y2: best.mid - best.sign * 8, class: 'lead-line' }));
		s.append(svg('circle', { cx: x(best.i), cy: y(best.v), r: 4, class: `d ${r.cls}` }), svg('line', { x1: best.box.l + 2, x2: best.box.l + 16, y1: best.mid, y2: best.mid, class: `l ${r.cls}` }),
			svg('text', { x: best.box.l + 21, y: best.mid + 4, class: 'tag' }, r.name));
	}
}

function chart() {
	const w = week(), m = w.modelos.v1, rival = reference('v1') ?? 'dnn', open = !w.dias_publicados, kept = data.resumen.modelos.v1?.en_banda;
	lines($('chart'), ['real', 'v1', 'v4', rival], open ? 'v1' : null, true);
	$('week-state').textContent = w.completa ? 'Semana cerrada: ya se conocen los siete días.'
		: open ? 'Todavía no hay precios reales de esta semana. OMIE publica cada día los del siguiente.'
			: `Semana en curso: hay precios reales de ${w.dias_publicados} de 7 días. No cuenta hasta tener los siete.`;
	$('chart-note').textContent = `Previsión del ${short(w.emision)}. Euros por megavatio hora (€/MWh) en el mercado mayorista.` + (open && m?.lo80 ? ' Zona clara: el margen de la oficial, que promete contener 8 de cada 10 horas.' : '') + (open && kept != null ? ` Hasta ahora ha contenido el ${pct(kept)}.` : '');
	$('mean').textContent = eur(m?.media);
	$('mean-at').textContent = `previsto por la oficial. ${w.completa ? `Fue ${eur(w.real.media)}.` : 'Aún no se sabe.'}`;
	const pick = m?.dia_barato, real = w.real.dia_barato;
	$('cheap').textContent = pick ? longDay(pick) : '–';
	$('cheap-at').textContent = pick ? `previsto a ${eur(m.dias[w.dias.indexOf(pick)])}. ${!real ? 'Aún no se sabe.' : real === pick ? '✓ Fue ese día.' : `Fue el ${longDay(real)}.`}` : '';
	$('error').textContent = eur(m?.mae);
	$('error-at').textContent = m?.mae == null ? 'Se sabrá cuando haya precios reales.' : `la oficial. ${[...(w.modelos.v4 ? ['v4'] : []), rival].map((k) => `${NAMES[k]}, ${eur(w.modelos[k]?.mae)}`).join('. ')}.${w.completa ? '' : ` Con ${w.dias_publicados} de 7 días.`}`;
	if ($('d-lines').open) allLines();
}

// Lines switched off from the legend; the choice lasts while the page is open.
const off = new Set(['v2', 'v3', 'lear', 'dnn', 'copia']);
function allLines() {
	const w = week(), known = ['real', ...ORDER].filter((k) => (k === 'real' ? w.dias_publicados : w.modelos[k]));
	lines($('line'), known.filter((k) => !off.has(k)), band, false);
	const focused = document.activeElement?.dataset?.line;
	$('legend').replaceChildren(...known.map((k) => {
		const s = svg('svg', { width: 22, height: 4, 'aria-hidden': 'true' });
		s.append(svg('line', { x1: 1, x2: 21, y1: 2, y2: 2, class: `l ${LINE[k]}` }));
		const b = el('button', { type: 'button', 'aria-pressed': String(!off.has(k)), 'data-line': k }, s, k === 'real' ? 'Real' : NAMES[k]);
		b.onclick = () => { off.has(k) ? off.delete(k) : off.add(k); allLines(); };
		return el('li', {}, b);
	}));
	$('legend').querySelector(`[data-line="${focused}"]`)?.focus();
}

// The official forecast and the main challenger for the newest week, side by side.  Their errors only use the closed
// weeks that both have, so neither is helped by weeks the other lacks.
function pair() {
	const w = data.semanas[0], keys = ['v1', 'v4'], m = keys.map((k) => w.modelos[k]), v = versus('v1', 'v4'), need = data.resumen.minimo;
	const line = (name, note, cells) => el('tr', {}, el('th', { scope: 'row' }, name, ...(note ? [el('small', {}, note)] : [])), ...cells.map((c) => el('td', {}, ...c)));
	const big = (t) => el('b', {}, t), max = v && Math.max(v.ours, v.theirs);
	const error = (value, cls) => { const bar = el('i', { className: cls }); bar.style.width = `${(value / max) * 100}%`; return [big(eur(value)), bar]; };
	$('pair').replaceChildren(
		el('caption', {}, `Semana del ${short(w.dias[0])} al ${short(w.dias.at(-1))}`),
		el('thead', {}, el('tr', {}, el('td'), el('th', { scope: 'col' }, NAMES.v1), el('th', { scope: 'col' }, NAMES.v4, el('small', {}, 'a prueba')))),
		el('tbody', {},
			line('Media prevista', '€/MWh', m.map((x) => [big(eur(x?.media))])),
			line('Laborable más barato', 'previsto', m.map((x) => [big(x?.dia_barato ? longDay(x.dia_barato) : '–')])),
			line('Fallo por hora', `€/MWh, ${v ? (v.weeks === 1 ? 'en la única semana cerrada de las dos' : `en las ${v.weeks} semanas cerradas de las dos`) : 'sin semanas en común'}`, v ? [error(v.ours, 'a'), error(v.theirs, 'b')] : [[big('–')], [big('–')]])));
	$('pair-note').textContent = (m[1] ? '' : 'Esta semana no hay previsión de la v4. ') +
		(v ? `${v.weeks < need ? 'Por ahora la v4 falla' : 'La v4 falla'} ${less(1 - v.theirs / v.ours)} que la oficial, con ${v.weeks < need ? `${v.weeks} de ${need} semanas` : weeks(v.weeks)}. ${wait(v.weeks)}` : 'Aún no comparten ninguna semana cerrada, así que no se pueden comparar.');
}

function headline(rival) {
	const v = rival && versus('v1', rival), need = data.resumen.minimo;
	$('score').hidden = !v;
	if (!v) return;
	const max = Math.max(v.ours, v.theirs), n = Math.min(v.weeks, need);
	$('t-score').textContent = `${v.weeks < need ? 'Por ahora la oficial falla' : 'La oficial falla'} ${less(v.less)} que ${KINDS[rival]}`;
	$('score-note').textContent = `Fallo medio por hora, en €/MWh, en ${weeks(v.weeks)}. Más corto es mejor. ${NAMES[rival]} es el mejor de los dos métodos de referencia en la investigación.`;
	$('duel').replaceChildren(row(NAMES.v1, v.ours, max, 'us'), row(NAMES[rival], v.theirs, max, 'ree'));
	$('ticks').setAttribute('aria-label', `${n} de ${need} semanas`);
	$('ticks').replaceChildren(...Array.from({ length: need }, (_, i) => el('i', { className: i < n ? 'on' : '' })));
	$('wait').replaceChildren(el('b', {}, v.weeks < need ? `${n} de ${need} semanas. ` : `${weeks(v.weeks)}. `), `${wait(v.weeks)} La meta es fallar al menos un ${pct(GOAL)} menos.`);
}

let picked = null; // the week the reader chose in the history; without one, the last
// One bar per closed week with the difference itself: up when we missed by less.  The weeks still to come are left as gaps.
function history(rival) {
	const rows = data.semanas.filter((w) => w.completa && w.modelos.v1 && w.modelos[rival]).map((w) => ({ w, ours: w.modelos.v1.mae, theirs: w.modelos[rival].mae, gain: w.modelos[rival].mae - w.modelos.v1.mae })).reverse();
	$('aciertos').hidden = !rows.length;
	if (!rows.length) return;
	$('t-hist').textContent = `La oficial falló menos ${rows.filter((r) => r.gain > 0).length} de ${weeks(rows.length)}`;
	const box = $('hist'), W = box.clientWidth, phone = W < 520, need = data.resumen.minimo, list = rows.slice(phone ? -12 : -26), n = list.length, slots = Math.max(need, n);
	const up = Math.max(...list.map((r) => r.gain), 1), down = Math.max(...list.map((r) => -r.gain), 1);
	const H = phone ? 270 : 290, top = 46, bottom = 74, k = (H - top - bottom) / (up + down), zero = top + up * k, step = W / slots, bar = Math.min(44, step * 0.66);
	const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'group', 'aria-label': `Diferencia de fallo de cada semana con ${NAMES[rival]}. Muévete con las flechas.` });
	s.append(svg('text', { x: 0, y: 14, class: 'side' }, '▲ Falló menos la oficial'), svg('text', { x: 0, y: H - 36, class: 'side' }, `▼ Falló menos ${NAMES[rival]}`));
	list.forEach((r, i) => {
		const cx = step * (i + 0.5), sign = r.gain > 0 ? 1 : -1, size = Math.max(2, Math.abs(r.gain) * k), end = zero - sign * size, q = Math.min(4, size, bar / 2), a = cx - bar / 2, b = cx + bar / 2;
		s.append(svg('path', { d: `M${a} ${zero}V${end + sign * q}Q${a} ${end} ${a + q} ${end}H${b - q}Q${b} ${end} ${b} ${end + sign * q}V${zero}Z`, class: sign > 0 ? 'win' : 'lose' }));
		if (n <= 12) s.append(svg('text', { x: cx, y: sign > 0 ? end - 7 : end + 17, 'text-anchor': 'middle', class: 'val' }, eur(Math.abs(r.gain))));
		if (step > 46) s.append(svg('text', { x: cx, y: H - 4, 'text-anchor': 'middle', class: 'axis' }, short(r.w.dias[0])));
		else if ((n - 1 - i) % Math.ceil(26 / step) === 0) s.append(svg('text', { x: cx, y: H - 16, 'text-anchor': 'middle', class: 'axis' }, day(r.w.dias[0], { day: 'numeric' })), svg('text', { x: cx, y: H - 2, 'text-anchor': 'middle', class: 'axis' }, day(r.w.dias[0], { month: 'short' })));
	});
	for (let i = n; i < slots; i++) s.append(svg('rect', { x: step * (i + 0.5) - bar / 2, y: zero - 9, width: bar, height: 18, rx: 4, class: 'slot' }));
	if (slots - n > 3) s.append(svg('text', { x: step * (n + slots) / 2, y: zero - 20, 'text-anchor': 'middle', class: 'side' }, `Faltan ${weeks(slots - n)}`));
	s.append(svg('line', { x1: 0, x2: W, y1: zero, y2: zero, class: 'zero' }));
	const say = (r) => `la oficial falló ${eur(r.ours)} €/MWh y ${NAMES[rival]}, ${eur(r.theirs)}.`;
	const hits = list.map((r, i) => svg('rect', { x: step * i, y: 20, width: step, height: H - 74, rx: 6, class: 'hit', role: 'button', 'aria-label': `${span(r.w)}: ${say(r)}` }));
	const pick = (i) => {
		$('read').replaceChildren(el('b', {}, `${span(list[i].w)}: `), say(list[i]));
		hits.forEach((e, j) => { e.classList.toggle('on', j === i); e.setAttribute('tabindex', j === i ? 0 : -1); e.setAttribute('aria-pressed', String(j === i)); });
	};
	hits.forEach((e, i) => {
		e.onpointerenter = e.onclick = e.onfocus = () => { picked = list[i].w.emision; pick(i); };
		e.onkeydown = (ev) => {
			const to = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: n - 1 }[ev.key];
			if (to == null) return;
			ev.preventDefault();
			hits[Math.max(0, Math.min(n - 1, to))].focus();
		};
	});
	s.append(...hits);
	const focused = box.contains(document.activeElement), was = list.findIndex((r) => r.w.emision === picked), start = was >= 0 ? was : n - 1;
	box.replaceChildren(s);
	pick(start);
	if (focused) hits[start].focus();
	$('hist-note').textContent = `Diferencia en €/MWh. La fecha es el lunes de cada semana.${n < rows.length ? ` Se ven las últimas ${n}.` : ''}`;
}

// Every rival scored on exactly the same weeks as the headline.
function ranking(rival) {
	const v = rival && versus('v1', rival), same = v ? ['dnn', 'lear', 'copia'].map((k) => [k, versus('v1', k)]).filter(([, x]) => x?.weeks === v.weeks) : [];
	$('all').hidden = same.length < 2;
	if ($('all').hidden) return;
	const list = [[NAMES.v1, v.ours, 'us'], ...same.map(([k, x]) => [NAMES[k], x.theirs, k === rival ? 'ree' : ''])].sort((a, b) => a[1] - b[1]);
	$('rank').replaceChildren(...list.map(([n, e, c]) => row(n, e, list.at(-1)[1], c)));
	$('all-note').textContent = `Fallo medio por hora en ${weeks(v.weeks)}, en €/MWh. OMIP da un solo precio para toda la semana, así que se compara aparte, por la media.`;
}

function cards(rival) {
	const card = (name, about, rows, say, foot, trial) => el('article', { className: trial ? 'card trial' : 'card' }, el('h3', {}, name), el('p', {}, about), ...rows, el('p', { className: 'say' }, say), el('p', { className: 'foot' }, foot));
	const official = [], v = rival && versus('v1', rival), omip = versus('v1', 'omip', 'error_media'), other = rival && versus('v1', rival, 'error_media');
	if (v) {
		const max = Math.max(v.ours, v.theirs);
		official.push(card('¿Cuánto costará cada hora?', 'Fallo medio por hora, en €/MWh.', [row(NAMES.v1, v.ours, max, 'us'), row(NAMES[rival], v.theirs, max, 'ree')], `${v.weeks < data.resumen.minimo ? 'Por ahora falla' : 'Falla'} ${less(v.less)} que ${NAMES[rival]}.`, `${weeks(v.weeks)}. ${wait(v.weeks)}`));
	}
	if (omip) {
		const list = [[NAMES.v1, omip.ours, 'us'], ...(other?.weeks === omip.weeks ? [[NAMES[rival], other.theirs, 'ree']] : []), ['OMIP', omip.theirs, '']], max = Math.max(...list.map((r) => r[1]));
		official.push(card('¿Cuánto costará la semana de media?', 'Fallo en la media semanal, en €/MWh. OMIP es el mercado de futuros.', list.map(([n, e, c]) => row(n, e, max, c)),
			`Falla ${less(omip.less)} que OMIP${other?.weeks === omip.weeks ? ` y ${less(other.less)} que ${NAMES[rival]}` : ''}.`, `${weeks(omip.weeks)}. ${wait(omip.weeks)}`));
	}
	const right = (k, list) => list.filter((w) => w.modelos[k].dia_barato === w.real.dia_barato).length;
	const days = data.semanas.filter((w) => w.completa && ['v1', 'copia'].every((k) => w.modelos[k]?.dia_barato));
	if (days.length) {
		const n = days.length, ours = right('v1', days), copy = right('copia', days), names = ['v1', ...(rival && days.every((w) => w.modelos[rival]) ? [rival] : []), 'copia'];
		official.push(card('¿Qué laborable será el más barato?', 'Semanas en que acertó el día.', names.map((k) => row(NAMES[k], right(k, days), n, { v1: 'us', [rival]: 'ree' }[k] ?? '', `${right(k, days)} de ${n}`)),
			ours < copy ? 'Copiar la semana pasada acierta más que la oficial.' : ours > copy ? 'Acierta más que copiar la semana pasada.' : 'Acierta lo mismo que copiar la semana pasada.', `${weeks(n)}. ${wait(n)}`));
	}
	$('official').replaceChildren(...official);

	const list = ['v4', 'v3', 'v2'].map((k) => [k, versus(k, 'v1')]).filter(([, x]) => x);
	$('trials').hidden = !list.length;
	if (!list.length) return;
	const top = [...list].sort((a, b) => b[1].less - a[1].less)[0], max = Math.max(...list.flatMap(([, x]) => [x.ours, x.theirs]));
	$('trials-best').textContent = top[1].less > 0.005 ? `La que mejor va es la ${top[0]}: falla ${less(top[1].less)} que la oficial, con ${weeks(top[1].weeks)}.` : 'Ninguna falla menos que la oficial por ahora.';
	$('trials-note').textContent = `Una aspirante solo pasa a oficial si cumple la regla escrita antes de empezar, con ${data.resumen.minimo} semanas. Cada una se compara con la oficial en las semanas que tienen las dos.`;
	$('trial').replaceChildren(...list.map(([k, x]) => card(NAMES[k], TRIALS[k], [row('Aspirante', x.ours, max, 'us'), row('Oficial', x.theirs, max)], `${x.weeks < data.resumen.minimo ? 'Por ahora falla' : 'Falla'} ${less(x.less)} que la oficial.`, `${x.weeks < data.resumen.minimo ? `${x.weeks} de ${data.resumen.minimo} semanas` : weeks(x.weeks)}. ${wait(x.weeks)}`, true)));
}

// The detail of the chosen week.
function weekDetails() {
	const w = week(), m = w.modelos, models = present(m), of = (key) => models.map((k) => m[k][key]), when = span(w);
	const bands = OURS.filter((k) => m[k]?.lo80);
	if (!$('line')) {
		const select = el('select', { id: 'band' });
		select.onchange = () => { band = select.value; allLines(); };
		fill('d-lines', '', el('figure', { id: 'line' }), el('ul', { className: 'legend', id: 'legend' }), el('label', { className: 'pick' }, 'Margen ', select), text('Pulsa un nombre para poner o quitar su línea. La zona clara es el margen del 80 % de la previsión elegida.'));
	}
	$('d-lines').querySelector('small').textContent = `Semana ${when}, con las líneas y el margen que elijas`;
	$('band').replaceChildren(...bands.map((k) => el('option', { value: k, selected: k === band }, NAMES[k])), el('option', { value: '', selected: !bands.includes(band) }, 'Ninguno'));

	const daily = (keys) => {
		const known = keys.filter((k) => k === 'real' || m[k]);
		if (known.every((k) => k === 'real')) return [];
		return [table(['Día', ...known.map((k) => (k === 'real' ? 'Real' : NAMES[k]))], [
			...w.dias.map((d, i) => [weekday(d), ...known.map((k) => eur((k === 'real' ? w.real : m[k]).dias[i]))]),
			['Media', ...known.map((k) => (k === 'real' ? (w.completa ? eur(w.real.media) : '–') : eur(m[k].media)))],
		])];
	};
	fill('d-days', `Semana ${when}, modelo a modelo`, title('La oficial y los métodos de referencia, €/MWh'), ...daily(['real', 'v1', 'dnn', 'lear']), title('Las aspirantes, €/MWh'), ...daily(['real', 'v4', 'v3', 'v2']), title('Los futuros y copiar, €/MWh'), ...daily(['real', 'omip', 'copia']));

	const scored = models.filter((k) => m[k].mae != null), first = [...scored].sort((a, b) => m[a].mae - m[b].mae)[0];
	fill('d-week', first ? `${when}: ${NAMES[first]}, con ${eur(m[first].mae)} €/MWh${w.completa ? '' : ` en ${w.dias_publicados} de 7 días`}` : `${when}: todavía no hay precios reales`,
		title('El fallo, €/MWh'), byModel(models, ['Por hora', 'Frente a copiar', 'En la media semanal'], [column(of('mae')), column(of('rmae'), two, null), column(of('error_media'))]),
		text('Con ✓, el que menos falló esa semana. «Frente a copiar» es ese fallo dividido entre el de copiar los precios de la semana anterior: por debajo de 1 aporta algo; 0,60 es un 40 % menos de fallo. En investigación se llama ', el('i', {}, 'relative MAE'), '.'),
		title('El laborable más barato'), byModel(models.filter((k) => m[k].dia_barato), ['Día elegido', 'Ahorro, €/MWh', 'Del ahorro posible'], ['dia_barato', 'ahorro', 'captura'].map((key, i) => models.filter((k) => m[k].dia_barato).map((k) => [(d) => weekday(d), eur, pct][i](m[k][key])))),
		text(`${w.real.dia_barato ? `El más barato fue el ${longDay(w.real.dia_barato)}. ` : ''}El ahorro es lo que se gana comprando el día elegido, frente a la media de lunes a viernes. Si es negativo, ese día salió más caro. 100 % es haber elegido el día más barato.`));
}

// The detail of all the closed weeks.
function totals(rival) {
	const w = week(), r = data.resumen, tot = present(r.modelos);
	// No winner is marked until there are enough weeks, and then only among models with the same number of them.
	const sum = (models, key, show, better = Math.min) => {
		const full = (k) => r.concluyente && r.modelos[k].semanas === r.semanas;
		const marked = column(models.map((k) => (full(k) ? r.modelos[k][key] : null)), show, better);
		return models.map((k, i) => (full(k) ? marked[i] : show(r.modelos[k][key])));
	};
	const count = (models) => models.map((k) => String(r.modelos[k].semanas));
	const own = OURS.filter((k) => w.modelos[k]?.lo80), all = tot.filter((k) => r.modelos[k].nota_banda != null), hit = r.modelos.v1?.en_banda;
	const meter = () => {
		const bar = el('i'), mark = el('span', {}, el('b', {}, `Promete ${pct(PROMISED)}`));
		bar.style.width = `${hit * 100}%`; mark.style.left = `${PROMISED * 100}%`;
		return el('div', { className: 'meter', role: 'img', 'aria-label': `Ha contenido el ${pct(hit)}; promete el ${pct(PROMISED)}.` }, bar, mark);
	};
	const inBand = (k, key) => w.modelos[k][key];
	fill('d-band', hit == null ? `Promete el ${pct(PROMISED)} de las horas` : `Promete el ${pct(PROMISED)} de las horas; el de la oficial ha contenido el ${pct(hit)}`,
		...(hit == null ? [] : [meter(), text(`El de la oficial ha contenido el ${pct(hit)} de las horas en ${weeks(r.modelos.v1.semanas)}${hit < PROMISED ? ': menos de lo que promete' : ''}.`)]),
		text('Un margen bueno contiene el precio real el 80 % de las horas y, a la vez, es lo más estrecho posible.'),
		...(all.length ? [title('Todas las semanas cerradas'), byModel(all, ['Semanas', 'Horas dentro', 'Ancho, €/MWh', 'Nota'], [count(all), sum(all, 'en_banda', pct, null), sum(all, 'ancho_banda', eur, null), sum(all, 'nota_banda', eur)])] : []),
		title(`Semana ${span(w)}`), byModel(own, ['Horas dentro', 'Ancho, €/MWh', 'Nota'], [own.map((k) => pct(inBand(k, 'en_banda'))), own.map((k) => eur(inBand(k, 'ancho_banda'))), column(own.map((k) => inBand(k, 'nota_banda')))]),
		text('La nota suma el ancho del margen y diez veces lo que el precio se sale de él: cuanto más baja, mejor. Así no gana un margen enorme que nunca falla.'));

	const picks = tot.filter((k) => r.modelos[k].ahorro != null);
	fill('d-total', tot.length ? `${weeks(r.semanas)} de las ${r.minimo} que hacen falta` : '', ...(tot.length ? [
		text(r.concluyente ? `Media de ${weeks(r.semanas)} cerradas, en €/MWh.` : `No concluyente: ${weeks(r.semanas)} de las ${r.minimo} que hacen falta. Con tan pocas el azar pesa mucho, así que no se marca ganador. Ojo: no todas las previsiones tienen las mismas semanas.`),
		title('El fallo'), byModel(tot, ['Semanas', 'Por hora', 'Frente a copiar', 'Acierto relativo'], [count(tot), sum(tot, 'mae', eur), sum(tot, 'rmae', two), sum(tot, 'relativo', two)]),
		text('El acierto relativo compara cada pareja solo en las semanas que comparten, así que empezar más tarde ni ayuda ni perjudica. Por debajo de 1 falla menos que el rival típico. OMIP no entra porque da un solo precio para toda la semana.'),
		title('La media semanal'), byModel(tot, ['Semanas', 'Fallo, €/MWh'], [count(tot), sum(tot, 'error_media', eur)]),
		title('El laborable más barato'), byModel(picks, ['Semanas', 'Ahorro, €/MWh', 'Del ahorro posible'], [count(picks), sum(picks, 'ahorro', eur, Math.max), sum(picks, 'captura', pct, Math.max)]),
	] : []));

	const pairs = OURS.map((a) => [a, ['v1', 'dnn', 'lear', 'copia'].filter((b) => b !== a && versus(a, b))]).filter(([, l]) => l.length), n = pairs.reduce((t, [, l]) => t + l.length, 0);
	fill('d-versus', n ? `${n} parejas, cada una en las semanas que tienen las dos` : '', ...pairs.flatMap(([a, l]) => [
		title(`${NAMES[a]}, fallo por hora`),
		table(['Frente a', NAMES[a], 'El otro', 'Falla', 'Semanas'], l.map((b) => { const x = versus(a, b); return [NAMES[b], eur(x.ours), eur(x.theirs), less(x.less).replace('un ', ''), String(x.weeks)]; })),
	]));

	fill('d-rule', `Tres condiciones y al menos ${r.minimo} semanas`,
		text('Se escribió antes de la primera previsión y no se rebaja. Es la misma para la oficial y para las aspirantes, y hay que cumplir las tres condiciones a la vez.'),
		...OURS.filter((k) => r.modelos[k] && reference(k)).flatMap((k) => {
			const best = reference(k), o = versus(k, 'omip', 'error_media');
			return [title(`${NAMES[k]}: ${r.modelos[k].semanas} de ${r.minimo} semanas`), table(['Condición', 'Pide', 'Por ahora'], [
				['Fallo por hora, frente al mejor de LEAR y DNN', `${pct(GOAL)} menos`, `${less(versus(k, best).less).replace('un ', '')} (${NAMES[best]})`],
				['Fallo en la media semanal, frente a OMIP', 'menos', o ? less(o.less).replace('un ', '') : '–'],
				['Parte del ahorro posible al elegir el día', pct(GOAL_SAVING), pct(r.modelos[k].captura)],
			])];
		}),
		text('La regla pide además descartar la suerte con una prueba estadística y ganar también a OMIP corregido por su prima. Eso no se calcula aquí: está en el ', el('a', { href: SCORE }, 'recuento oficial'), ', que se hace los sábados y puede ir una semana por detrás de esta página.'));
}

function render() {
	const rival = reference('v1');
	$('week').replaceChildren(...data.semanas.map((w) => el('option', { value: w.emision, selected: w === week() }, span(w))));
	pair(); headline(rival); weekDetails(); chart(); history(rival); ranking(rival); cards(rival); totals(rival);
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
$('week').onchange = (e) => { chosen = e.target.value; weekDetails(); chart(); totals(reference('v1')); };
$('d-lines').addEventListener('toggle', () => data && chart());
load();
setInterval(load, 5 * 60 * 1000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
let timer;
addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => { if (data) { chart(); history(reference('v1')); } }, 150); });
