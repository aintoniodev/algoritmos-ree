// Serves the static pages of public/ and, under /<page>/datos.json, the data each one reads.  The data live in a public
// branch of the repository, so refreshing them needs no deploy.
const RAW = 'https://raw.githubusercontent.com/aintoniodev/algoritmos-ree/';
const FEEDS = {
	'/demanda/datos.json': `${RAW}live/web/datos.json`,
	'/precio/datos.json': `${RAW}live/web-precio/precio.json`,
};
const TTL = 120; // seconds
const SITE = 'aintonio.dev';
const OURS = /^\/(demanda|precio)(\/|$)/;

const HEADERS = {
	'content-security-policy':
		"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
	'referrer-policy': 'no-referrer',
	'x-content-type-options': 'nosniff',
	'x-frame-options': 'DENY',
};

function secure(response) {
	const out = new Response(response.body, response);
	for (const [k, v] of Object.entries(HEADERS)) out.headers.set(k, v);
	return out;
}

async function feed(url) {
	const reply = (body, status, cache) =>
		secure(new Response(body, { status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': cache } }));
	try {
		const r = await fetch(url, { cf: { cacheTtlByStatus: { '200-299': TTL, '400-599': 0 }, cacheEverything: true } });
		if (r.ok) return reply(await r.text(), 200, `public, max-age=${TTL}`);
	} catch (e) {
		console.error('feed', url, String(e));
	}
	return reply('{"error":"sin datos"}', 502, 'no-store');
}

export default {
	async fetch(request, env) {
		const { hostname, pathname } = new URL(request.url);
		// The routes also catch /demandas or /precio-x.  Those belong to the main site, the Custom Domain of this address:
		// fetch() goes to it and never back to a route.
		if (hostname === SITE && !OURS.test(pathname)) return fetch(request);
		if (request.method !== 'GET' && request.method !== 'HEAD') {
			return secure(new Response('Method not allowed', { status: 405, headers: { allow: 'GET, HEAD' } }));
		}
		return FEEDS[pathname] ? feed(FEEDS[pathname]) : secure(await env.ASSETS.fetch(request));
	},
};
