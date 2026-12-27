// Which forecast starts when.  The clock ticks at these minutes of every hour and decides by the time in Madrid, which
// also covers the changes of clock (whole hours, so the minutes are the same in UTC).
const MINUTES = [10, 20, 42];

/** The job that starts at `ms`, or null. */
export function jobAt(ms) {
	const parts = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Madrid', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }).formatToParts(ms);
	const { day, hour, minute } = Object.fromEntries(parts.map((p) => [p.type, p.value]));
	const at = `${hour}:${minute}`;
	if (at === '09:20') return 'dayahead';
	if (at === '23:10') return 'midnight'; // it also makes the 23:50 intraday issues, which the midnight one reads
	if (at === '00:10' && day === '01') return 'monthly';
	return minute === '42' && hour !== '23' ? 'intraday' : null;
}

/** The first tick after `ms`. */
export function nextTick(ms) {
	const hour = Math.floor(ms / 36e5) * 36e5;
	return [...MINUTES, 60 + MINUTES[0]].map((m) => hour + m * 6e4).find((t) => t > ms);
}
