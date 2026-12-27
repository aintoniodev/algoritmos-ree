// Starts the forecast workflow some minutes before each issue.  Cron triggers are in UTC, so this runs at minutes 10, 20
// and 42 of every hour and decides by the time in Madrid, which also covers the changes of clock.
const URL = 'https://api.github.com/repos/aintoniodev/algoritmos-ree/actions/workflows/forecast.yml/dispatches';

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

export default {
	async scheduled(event, env) {
		const job = jobAt(event.scheduledTime);
		if (!job) return;
		for (let k = 0; ; k++) {
			const r = await fetch(URL, {
				method: 'POST',
				headers: { authorization: `Bearer ${env.GITHUB_TOKEN}`, accept: 'application/vnd.github+json', 'user-agent': 'gridfc-cron' },
				body: JSON.stringify({ ref: 'main', inputs: { job } }),
			}).catch((e) => ({ ok: false, status: String(e) }));
			if (r.ok) return console.log('started', job);
			if (k === 3) throw new Error(`${job}: GitHub answered ${r.status}`);
			await scheduler.wait(5000 * (k + 1));
		}
	},
};
