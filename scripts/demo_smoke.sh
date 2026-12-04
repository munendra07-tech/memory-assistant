#!/usr/bin/env bash
# Use a running public demo the way a visitor does: the page, store a fact, recall it, another visitor sees
# nothing, forget it. Usage: scripts/demo_smoke.sh http://127.0.0.1:8000  (CI runs it against both demo images;
# it also works against the live demo).
set -euo pipefail
BASE="${1:?usage: demo_smoke.sh BASE_URL}"
USER_ID="demo-smoke-$(date +%s)-$RANDOM"

for i in $(seq 1 60); do
  curl -sf "$BASE/health" > /dev/null && break
  sleep 2
done
curl -sf "$BASE/health" > /dev/null

curl -sf "$BASE/" | grep -q "do not enter personal information"
curl -sf -X POST "$BASE/chat" -H 'Content-Type: application/json' \
  -d "{\"user_id\": \"$USER_ID\", \"message\": \"I live in Pune.\"}" > /dev/null
curl -sf -X POST "$BASE/chat" -H 'Content-Type: application/json' \
  -d "{\"user_id\": \"$USER_ID\", \"message\": \"Where do I live?\"}" | grep -q "User lives in Pune"
curl -sf "$BASE/memories/$USER_ID-other" | grep -qx '\[\]'
curl -sf -X DELETE "$BASE/memories/$USER_ID" | grep -q '"deleted":1'
echo "demo smoke test passed against $BASE"
