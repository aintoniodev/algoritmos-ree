// Starts the forecast workflow some minutes before each issue, and the one of the price page every hour.
import { DurableObject } from 'cloudflare:workers';
import { jobAt, nextTick } from './schedule.js';

const WORKFLOWS = 'https://api.github.com/repos/aintoniodev/algoritmos-ree/actions/workflows/';

export class Clock extends DurableObject {
	/** Sets the alarm if there is none; harmless to call at any time.  Returns the next tick, the last start and when the token of
	 *  GitHub expires (null: it did not say). */
	async status() {
		const { storage } = this.ctx;
		if ((await storage.getAlarm()) === null) await this.plan(Date.now());
		return { next: new Date(await storage.get('due')).toISOString(), last: (await storage.get('last')) ?? null, expires: (await storage.get('expires')) ?? null };
	}

	async plan(after) {
		const due = nextTick(after);
		await this.ctx.storage.put('due', due);
		await this.ctx.storage.setAlarm(due);
	}

	async alarm() {
		const due = await this.ctx.storage.get('due');
		await this.plan(Math.max(due, Date.now())); // first the next tick, so that no failure can stop the clock
		const job = jobAt(due);
		if (!job) return;
		const result = await this.start(job);
		await this.ctx.storage.put('last', { job, due: new Date(due).toISOString(), result });
	}

	async start(job) {
		const [file, inputs] = job === 'price' ? ['price-page.yml', {}] : ['forecast.yml', { job }];
		for (let k = 0; ; k++) {
			const r = await fetch(`${WORKFLOWS}${file}/dispatches`, {
				method: 'POST',
				headers: { authorization: `Bearer ${this.env.GITHUB_TOKEN}`, accept: 'application/vnd.github+json', 'user-agent': 'gridfc-cron' },
				body: JSON.stringify({ ref: 'main', inputs }),
			}).catch((e) => ({ ok: false, status: String(e) }));
			const expires = r.headers?.get('github-authentication-token-expiration');
			if (expires) await this.ctx.storage.put('expires', expires);
			if (r.ok) return 'started';
			console.error(job, 'try', k + 1, 'GitHub answered', r.status);
			if (k === 3) return `failed: ${r.status}`;
			await scheduler.wait(5000 * (k + 1));
		}
	}
}

export default {
	async fetch(request, env) {
		if (request.method !== 'GET') return new Response(null, { status: 405 });
		return Response.json(await env.CLOCK.getByName('clock').status(), { headers: { 'cache-control': 'no-store' } });
	},
};
