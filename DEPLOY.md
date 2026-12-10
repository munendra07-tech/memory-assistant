# Deployment guide

How to run Memory Assistant in a container and put it on the internet safely.

## What has and has not been verified

| Item | Status |
|---|---|
| App, API-key auth, rate limiting, delete-all, validation, tests (160 as of the MCP auth merge) | Run and passing; rate limit and delete-all also checked on a live server |
| Package installs from `pyproject.toml` + `app/` alone, server starts, health check command works | Run in a clean directory, mimicking the image's steps |
| `docker-compose.yml` syntax; refuses to start without `API_KEY` | Run (`docker compose config`) |
| `docker build` of the Dockerfile | Run on 2026-11-27 (Docker 29.9.3, `python:3.12-slim`): builds, container runs as uid 10001, `/health` ok, built-in HEALTHCHECK reports healthy. The build sandbox needed its own CA certificate added for pip (its network proxy re-signs HTTPS); that was done in a temporary copy, not in the Dockerfile, so a normal network is expected to need nothing. |
| App talking to a real Qdrant **server** (`QDRANT_URL`) | Run on 2026-11-27 with `qdrant/qdrant:v1.20.0` and `EMBEDDER=hash`: a stored fact survived replacing the app container, a request without the key got 401, and another user saw nothing. Run with plain `docker run` on one network; the compose file itself is covered by the next row. **Not run:** fastembed inside Docker, a hosted Qdrant |
| `qdrant/qdrant:v1.20.0` image tag exists | Checked 2026-11-27: Docker Hub lists the tag and the image pulled (the first pull hit a rate limit, 429; a retry worked) |
| Real embedding model (fastembed, bge-small-en-v1.5) in the evals | Run; results in the README. **Not run** inside Docker or the server |
| Claude client (`LLM_PROVIDER=anthropic`) | Tested offline with a fake client and real SDK response objects. Run against the real API as the eval's fact extractor on 2026-11-28 (`claude-haiku-5-5`, 81 calls, see README). **The chat reply path has not been run against the real API** |
| Any real language model, end to end | **Not run.** No key yet |
| HTTPS, hosting-provider steps below | Option C (Render, demo mode) **run** on 2026-12-05: https://memory-assistant-demo.onrender.com, served over HTTPS by Render. Options A and B: **not run**, written from general practice; check each provider's current docs. |
| Public demo on Render (Option C) | Run on 2026-12-05: `scripts/demo_smoke.sh` passed against the live URL (page, store, recall, isolation, forget); 0.7-1.1 s per message; rate limit 30 per minute per visitor, checked with no header, a fixed forged `X-Forwarded-For` and a new forged address per request (30 allowed, then 429 in all three) after measuring Render's header shape. Hugging Face (Option D) was **not** run: Docker Spaces need PRO |

| `docker compose up` with the real `docker-compose.yml` (app + Qdrant server) | Run on 2026-11-27 with `scripts/compose_smoke.sh`: stack comes up, 401 without the key, facts stored, a fact survived restarting only the app container, no leak between users, Qdrant not reachable from the host, app runs as uid 10001. Also run by CI on every push. The sandbox run needed its CA certificate patched into a temporary copy of the Dockerfile. **Not run:** fastembed inside the compose stack, a hosted Qdrant |
| MCP server against a real Qdrant server (`qdrant/qdrant:v1.20.0`, `EMBEDDER=hash`) | Run on 2026-11-27 with a throwaway script (not in the test suite): over stdio, a fact stored by one server process was recalled by a brand-new process; a keyed fact was replaced (`updated`); `forget` as another user returned `deleted: false` and as the owner `deleted: true`. Over HTTP with `MCP_API_KEY` and `MCP_USER_ID=ravi`, a caller claiming `user_id=asha` got only ravi's memory. Qdrant ran as a plain container reached on 127.0.0.1, not inside compose |
| MCP server over HTTP with `MCP_API_KEY` (401 without the key, user pinning, refuses to start without a key) | Run: 11 tests, and a manual check of the CLI with curl (401, 401, 200). **Not run:** behind HTTPS, with a real MCP client other than the SDK's, or against a real Qdrant server |

So the first thing to do on your machine is run the steps in "Run it locally" and fix anything that breaks.

## Read this before putting it on the internet

This service stores things people tell it about themselves. Treat it as holding personal data.

1. **Always set `API_KEY` (or `USER_KEYS`).** Without a key, anyone who finds the URL can read or delete every
   user's memories and use your language-model quota. With a key set, only `/health` is open. `API_KEY` can act
   for any user; if clients act for one user each, give each a key in `USER_KEYS` so a leaked key exposes one
   user, not all of them.
2. **Never publish Qdrant.** The compose file keeps it on a private network. Do not add a `ports:`
   entry for it, and do not open port 6333 in a firewall.
3. **Use HTTPS.** The API key travels in a header. Over plain HTTP it can be read in transit.
4. **Cap spend.** If you set `LLM_API_KEY`, set a monthly spending limit with the provider. `/chat` is
   limited to `RATE_LIMIT_PER_MINUTE` calls (default 30) per client address, but that limit lives in one
   process and is by network address, so behind a proxy or with several instances it is weaker than it
   looks. The provider-side cap is the real protection.
5. **Say what is stored.** A public demo should tell visitors not to enter sensitive information.
6. **Keep secrets out of git.** `.env` is ignored by `.gitignore`. Never paste keys into code,
   issues or screenshots. If one leaks, rotate it.

7. **MCP over HTTP.** Stdio mode (what Claude Desktop uses) has no network port and needs no key.
   `--http` mode needs `MCP_API_KEY`, binds to 127.0.0.1 by default, and has no TLS of its own: use an
   HTTPS reverse proxy. One shared key means anyone holding it can act as any `user_id`; set
   `MCP_USER_ID` for a single-user deployment. Per-user keys (`USER_KEYS`) cover the REST API only; MCP over
   HTTP still has one key and no rate limit.

Built: `DELETE /memories/{user_id}` erases everything remembered about one user.
Not built yet, worth adding before real users: a shared (multi-instance) rate limiter, request logging
without message text, and automatic memory expiry.

## Run it locally

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"   # paste the output as API_KEY in .env
docker compose up --build
```

Check it (replace `YOUR_KEY`):

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/chat \
  -H 'X-API-Key: YOUR_KEY' -H 'content-type: application/json' \
  -d '{"user_id":"asha","message":"I live in Pune."}'
curl -s localhost:8000/memories/asha -H 'X-API-Key: YOUR_KEY'
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/memories/asha   # expect 401 (no key)
```

Restart test: `docker compose restart app`, then list the memories again. They should still be
there, because Qdrant keeps them in the `qdrant_storage` volume. (With no `QDRANT_URL` the app uses
in-memory mode and **loses everything on restart**.)

## Configuration

| Variable | Needed | Meaning |
|---|---|---|
| `API_KEY` | Yes in production | Clients send it as the `X-API-Key` header. It can act for any `user_id`, so keep it for your own backend or admin use |
| `USER_KEYS` | Optional | Per-user keys for the REST API: `user_id:key,user_id:key` (each key at least 16 characters). A request with a user's key may only touch that user: any other `user_id` gets 403 before anything is read or written. Works with or without `API_KEY`; a malformed value, a repeated key or a key equal to `API_KEY` stops the server at start. Refused in demo mode |
| `QDRANT_URL` | For persistence | e.g. `http://qdrant:6333`. Unset means in-memory (data lost on restart) |
| `QDRANT_API_KEY` | For a hosted Qdrant | Passed to the Qdrant client |
| `QDRANT_PATH` | Optional | A folder for on-disk memory without a server (single process; ignored if `QDRANT_URL` is set). Meant for a laptop and Claude Desktop, not for a deployed service |
| `LLM_PROVIDER` | Optional | `anthropic` for Claude (needs `ANTHROPIC_API_KEY` and `LLM_MODEL`), or leave empty for an OpenAI-style server |
| `ANTHROPIC_API_KEY`, `LLM_EFFORT`, `LLM_MAX_TOKENS` | With `anthropic` | Key from the Anthropic console, effort level (or `none`), and the reply length cap |
| `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` | Optional | An OpenAI-style model. Without any model settings: offline echo mode |
| `EXTRACTOR` | Optional | `rules` (default) or `llm`, which needs a real model |
| `EXTRACTOR_LLM_MODEL`, `REPLY_LLM_MODEL` | Optional | A separate model for fact extraction / chat replies (also `*_LLM_EFFORT`, `*_LLM_MAX_TOKENS`). Fall back to `LLM_MODEL` |
| `EMBEDDER` | Optional | `hash` (default, offline baseline) or `fastembed` (needs the `[local]` extra) |
| `RETRIEVAL` | Optional | `auto` (default): hybrid search (embedding + BM25 keywords) for a new collection, and dense for a collection created before hybrid existed (with a logged warning). `hybrid` requires keyword vectors and refuses to start on an old collection; `dense` is embedding search only. Hybrid raised LoCoMo recall@5 from 0.486 to 0.561, but search p50 went from 66 ms to 193 ms, and keyword scores use word statistics from the whole collection (see docs/DESIGN.md) |
| `RECENCY` | Optional | Recency-aware ranking, **on by default for the REST API**; `0` turns it off. The MCP server keeps it off unless `RECENCY=1`, because assistants store facts with quick separate calls and that path was not measured. Within the top 20 results a newer memory moves up at most 3 places; facts from one message share one timestamp. On LongMemEval-S update questions it puts the new value first in 0.729 of questions against 0.471, with no own-set case lost; LoCoMo recall@1 falls from 0.285 to 0.247 (see README) |
| `RERANKER` | Optional | `none` (default) or `minilm`: re-orders the top 50 by embedding with a cross-encoder (`[local]` extra, ~80 MB download). On LoCoMo it raised recall@5 from 0.486 to 0.655, but search p50 went from 90 ms to 611 ms on a laptop CPU, and it lost one case on each of the repo's own eval sets (see README) |
| `RATE_LIMIT_PER_MINUTE` | Optional | Calls to `/chat` per client address per minute. Default 30, `0` disables |
| `SHOW_CLIENT_ADDRESS` | Diagnostic only | `1` adds `/debug/client`, which shows a caller only their own forwarded headers and the rate-limit key, to set `TRUST_PROXY_HOPS` on a new host. Turn it off afterwards |
| `TRUST_PROXY_HOPS` | Behind a proxy | How many proxies in front of the app append to `X-Forwarded-For`. Default 0 (use the connection address). With N, the Nth address from the right is the client; addresses further left were written by the client and are ignored, so they cannot dodge the limit. Set it only to the real number of proxies |
| `DEMO` | Public demo only | `1` serves a demo page at `/`, refuses to start if `API_KEY` is set (a public page cannot keep a secret), deletes old memories and caps the store. Never use it for real data |
| `DEMO_RETENTION_HOURS`, `DEMO_MAX_MEMORIES` | With `DEMO=1` | Memories older than this are deleted (default 24 hours, checked at most every 10 minutes when a message arrives); once this many are stored, new messages get 503 (default 5000) |
| `PORT` | Set by most hosts | Port the server listens on. Default 8000 |
| `MCP_API_KEY` | For MCP over HTTP | Required by `python -m app.mcp_server --http`; clients send `Authorization: Bearer <key>`. The server exits without it |
| `MCP_USER_ID` | Optional | Pins every MCP tool call to this one user; the caller's `user_id` is ignored |

## Option A: one small server (VPS) with HTTPS

Good for learning and for a portfolio demo. You manage the machine.

1. Create a small Linux server with Docker installed, and point a domain name at its IP address.
2. Copy the project onto it (`git clone` your repo) and create `.env` with a real `API_KEY`.
3. Add HTTPS with a reverse proxy. One common choice is Caddy, which obtains certificates
   automatically. A `Caddyfile` such as:

   ```
   memory.example.com {
       reverse_proxy app:8000
   }
   ```

   Run Caddy on the same compose network as `app`, publishing ports 80 and 443 for Caddy only, and
   remove the `ports:` entry from `app` so the app is reachable only through Caddy.
4. Open only ports 22 (SSH), 80 and 443 in the firewall.
5. `docker compose up -d --build`, then run the checks above against `https://memory.example.com`.

## Option B: a container platform plus hosted Qdrant

Good if you do not want to manage a server.

1. Create a hosted Qdrant cluster. Note its URL and API key.
2. Create a service on a container hosting platform from your GitHub repo, using the Dockerfile.
3. Set environment variables: `API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and optionally the `LLM_*` ones.
4. Set the health check path to `/health`.
5. Run **one** instance. Memories live in Qdrant, so the app itself is stateless, but only if
   `QDRANT_URL` is set. Without it, every instance has its own empty in-memory store.
6. Check pricing and free-tier limits on the provider's own pages before you rely on them.

## Option C: the public demo on Render (free plan)

A demo anyone can open, not a place for real data: no API key, an offline echo instead of a language model (so it
costs nothing to run), the real embedding model and hybrid search, memories deleted after 24 hours and whenever the
service restarts or sleeps. [`render.yaml`](render.yaml) describes the service and
[`deploy/render/Dockerfile`](deploy/render/Dockerfile) builds it from this repository; the `docker` CI job builds that
image and uses it end to end with [`scripts/demo_smoke.sh`](scripts/demo_smoke.sh). Measured on a laptop, the demo
uses about 280 MB of memory at peak, within the free plan's 512 MB.

1. Create a Render account and connect your GitHub account in your browser.
2. In Render choose **New** → **Blueprint**, pick this repository, and confirm. Render reads `render.yaml` and builds
   the image (the embedding model is downloaded during the build).
3. When the service shows *Live*, open its `onrender.com` URL and try: "I live in Pune", "I live in Delhi", "Where do I
   live?", then *Forget me*. `bash scripts/demo_smoke.sh https://<your-service>.onrender.com` checks the same from a
   terminal.
4. Every push to `main` redeploys it (`autoDeploy` in `render.yaml`).

Limits: a free service sleeps after about 15 minutes without visitors, and the next visitor waits about a minute for it
to start; memories do not survive that. It runs on a small share of a CPU, so search is slower than on a laptop. Rate
limiting uses `TRUST_PROXY_HOPS=3`, measured on the live service on 2026-12-05: Render's `X-Forwarded-For` reads
`<anything the client sent>, <client>, <Cloudflare edge>, <Render load balancer>`. With 1, the limit keyed on the load
balancer's address, which changes per request, so no visitor was ever limited. If Render changes its proxies, set
`SHOW_CLIENT_ADDRESS=1` for a moment: `/debug/client` shows a caller their own forwarded headers and the key the limiter
uses. Check the free plan's current terms on Render's own pages.

## Option D: the same demo on Hugging Face Spaces (needs PRO)

As of 2026-12-04 Hugging Face asks for a PRO subscription to run Docker Spaces, even on CPU basic hardware (found
when creating one on a free account returned 402 Payment Required). With PRO, create a Docker Space and upload
[`deploy/hf-space/Dockerfile`](deploy/hf-space/Dockerfile) and [`deploy/hf-space/README.md`](deploy/hf-space/README.md);
the image installs the app from GitHub at `MEMORY_ASSISTANT_REF` (`main` by default). The `docker` CI job builds and
uses this image too. A Space sleeps after about 48 hours without visitors.

## Operating it

- **Logs:** `docker compose logs -f app`. Do not add logging of message text.
- **Update:** `git pull && docker compose up -d --build`.
- **Roll back:** `git checkout <previous-commit> && docker compose up -d --build`.
- **Back up memories:** the `qdrant_storage` volume holds them. Qdrant also offers snapshots. Check its
  documentation for the current procedure before relying on a backup.
- **Delete one user's memories:** `curl -X DELETE localhost:8000/memories/USER_ID -H 'X-API-Key: YOUR_KEY'`.
- **Delete everything:** `docker compose down -v` removes the containers **and all stored memories**.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `docker compose` says `API_KEY` is missing | `.env` is missing or has an empty `API_KEY` |
| 401 on every call | Missing or wrong `X-API-Key` header |
| App container restarts at startup | Qdrant not reachable. Check `QDRANT_URL` and `docker compose logs qdrant` |
| Memories vanish after a restart | `QDRANT_URL` not set, so it is using in-memory mode |
| Qdrant version warning in the logs | Client and server versions differ by more than one minor version. Align the image tag |
| 429 from `/chat` | Rate limit reached. Wait for the `Retry-After` seconds, or raise `RATE_LIMIT_PER_MINUTE` |
| 502 from `/chat` | The language model call failed. Check `LLM_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL` |
| Image pull fails for Qdrant | The pinned tag may not exist. Choose one close to your `qdrant-client` version |

## After deploying

Put the live URL, the date you tested it, and the eval numbers you actually measured in the README.
Only claim what you ran.
