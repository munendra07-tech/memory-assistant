"""The page served at / in demo mode (DEMO=1): a minimal client for /chat and /memories.

Plain HTML and JavaScript with no external files, so it works on any host. Every value from the server is shown
with textContent, never as HTML, so a stored memory cannot inject markup. Each browser gets a random user id,
kept in localStorage, so visitors do not see each other's memories.
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Memory Assistant: public demo</title>
<style>
  :root { color-scheme: light dark; --line: #8884; --muted: #888; --accent: #2f6fde; }
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 0 auto; padding: 1rem; }
  .banner { border: 1px solid #c9302c; border-radius: 6px; padding: .6rem .8rem; margin-bottom: 1rem; }
  form { display: flex; gap: .5rem; }
  input[type=text] { flex: 1; padding: .55rem; font: inherit; border: 1px solid var(--line); border-radius: 6px; }
  button { padding: .55rem .9rem; font: inherit; border-radius: 6px; border: 1px solid var(--line); cursor: pointer; }
  button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  section { border-top: 1px solid var(--line); margin-top: 1rem; padding-top: .5rem; }
  h2 { font-size: 1rem; margin: .3rem 0; }
  ul { padding-left: 1.2rem; margin: .3rem 0; }
  .muted { color: var(--muted); font-size: .9rem; }
  .error { color: #c9302c; }
</style>
</head>
<body>
<h1>Memory Assistant</h1>
<p class="banner"><strong>Public demo: do not enter personal information.</strong>
Everything stored here is deleted after 24 hours, and whenever the demo restarts.</p>
<p>Tell it a fact, like <em>"I live in Pune"</em>, <em>"I work as a teacher"</em> or <em>"I like tea"</em>. Then change
one (<em>"I live in Delhi"</em>) and ask about it (<em>"Where do I live?"</em>). It stores short facts, finds them again
by meaning and keywords, and replaces a fact when it changes.</p>
<p class="muted">This demo picks out facts with simple rules, so plain sentences about yourself work best ("I moved to
Delhi", "I work at ...", "Call me ..."); indirect ones such as "Pune has been home for years" are not understood. Replies come from an offline echo, not a language model: the memory is
what this demo shows.</p>

<form id="chat">
  <input id="message" type="text" maxlength="4000" required autocomplete="off" placeholder="I live in Pune"
         aria-label="Message">
  <button class="primary" type="submit">Send</button>
</form>
<p id="status" class="muted" role="status" aria-live="polite"></p>

<section aria-labelledby="h-turn">
  <h2 id="h-turn">Last message</h2>
  <p id="reply" class="muted">Nothing sent yet.</p>
  <p class="muted">Recalled for it:</p><ul id="used"></ul>
  <p class="muted">Stored or replaced by it:</p><ul id="stored"></ul>
</section>

<section aria-labelledby="h-all">
  <h2 id="h-all">Everything remembered about you</h2>
  <ul id="all"></ul>
  <button id="forget" type="button">Forget me</button>
  <p class="muted">Your demo id: <code id="uid"></code></p>
</section>

<p class="muted">Source, measurements and limits:
<a href="https://github.com/munendra07-tech/memory-assistant">github.com/munendra07-tech/memory-assistant</a></p>

<script>
const uid = localStorage.getItem("demo-user-id") || ("demo-" + crypto.randomUUID());
localStorage.setItem("demo-user-id", uid);
document.getElementById("uid").textContent = uid;
const $ = (id) => document.getElementById(id);

function fill(list, memories, empty) {
  const ul = $(list);
  ul.replaceChildren();
  if (!memories.length) { const li = document.createElement("li"); li.className = "muted"; li.textContent = empty; ul.append(li); return; }
  for (const m of memories) {
    const li = document.createElement("li");
    li.textContent = m.text + (m.previous_text ? "  (was: " + m.previous_text + ")" : "");
    ul.append(li);
  }
}

async function call(method, path, body) {
  const res = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {},
                                  body: body ? JSON.stringify(body) : undefined });
  if (!res.ok) {
    let detail = res.status + " " + res.statusText;
    try { const j = await res.json(); if (typeof j.detail === "string") detail = j.detail; } catch (e) {}
    throw new Error(res.status === 429 ? "Too many messages; wait a minute." : detail);
  }
  return res.json();
}

async function refresh() {
  try { fill("all", await call("GET", "/memories/" + encodeURIComponent(uid)), "Nothing yet."); }
  catch (e) { $("status").textContent = e.message; $("status").className = "error"; }
}

$("chat").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = $("message").value.trim();
  if (!message) return;
  $("status").textContent = "Sending..."; $("status").className = "muted";
  try {
    const r = await call("POST", "/chat", { user_id: uid, message });
    $("reply").textContent = r.reply;
    fill("used", r.memories_used, "Nothing relevant was remembered.");
    fill("stored", r.memories_stored.concat(r.memories_updated), "No new fact found in this message.");
    $("message").value = "";
    $("status").textContent = "";
    await refresh();
  } catch (e) { $("status").textContent = e.message; $("status").className = "error"; }
});

$("forget").addEventListener("click", async () => {
  try {
    const r = await call("DELETE", "/memories/" + encodeURIComponent(uid));
    $("status").textContent = "Deleted " + r.deleted + (r.deleted === 1 ? " memory." : " memories."); $("status").className = "muted";
    await refresh();
  } catch (e) { $("status").textContent = e.message; $("status").className = "error"; }
});

refresh();
</script>
</body>
</html>
"""
