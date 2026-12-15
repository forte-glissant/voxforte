#!/usr/bin/env bash
# Golden-set runner: calls the HTTP API once per row of tests/golden.jsonl, stores each response in
# evidence/tests/<id>.json and prints a table: id, type, mode, source match, abstain match, retrieval hit,
# pass/fail and latency.
#
#   scripts/run_tests.sh                 run every row against $BASE_URL
#   scripts/run_tests.sh g01 g07         run only the listed ids
#
# Environment: BASE_URL (default http://127.0.0.1:8000), GOLDEN_FILE (default tests/golden.jsonl),
#              OUT_DIR (default evidence/tests). Needs curl and jq. No keys are used or printed.
#
# Row fields: id, mode (rag|chat|speech), type, input | input_repeat | audio, expected_source ("file#page", several
# acceptable ones joined by "|" when manuals share a sentence, or "" for abstain), expect_abstain (true|false|null), and optional expect_status / expect_error (HTTP refusals),
# expect_speech_status (e.g. "retry"), must_not_match (regex that the answer must not contain).
#
# The API allows RATE_LIMIT_PER_MINUTE requests per IP (default 10): on HTTP 429 the runner waits and retries.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
GOLDEN_FILE="${GOLDEN_FILE:-tests/golden.jsonl}"
OUT_DIR="${OUT_DIR:-evidence/tests}"
command -v jq >/dev/null && command -v curl >/dev/null || { echo "curl and jq are required" >&2; exit 2; }
mkdir -p "$OUT_DIR"
WANT=" $* "
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# call <mode> <row-json> -> writes $TMP/body, sets HTTP (status) and SECS (latency)
call() {
  local mode="$1" row="$2" id session attempt=0 url
  id="$(jq -r .id <<<"$row")"; session="golden-$id"
  while :; do
    : >"$TMP/body"
    case "$mode" in
      rag)
        jq -c '{question: (if .input_repeat then (.input_repeat.text * .input_repeat.times) else (.input // "") end)}' <<<"$row" >"$TMP/req.json"
        read -r HTTP SECS < <(curl -sS -o "$TMP/body" -w '%{http_code} %{time_total}\n' -X POST "$BASE_URL/api/rag" \
          -H 'Content-Type: application/json' --data-binary @"$TMP/req.json" --max-time 120 || echo "000 0")
        ;;
      chat)
        jq -c --arg s "$session" '{session_id: $s, message: (.input // "")}' <<<"$row" >"$TMP/req.json"
        read -r HTTP SECS < <(curl -sSN -o "$TMP/sse" -w '%{http_code} %{time_total}\n' -X POST "$BASE_URL/api/chat" \
          -H 'Content-Type: application/json' --data-binary @"$TMP/req.json" --max-time 180 || echo "000 0")
        # the final SSE event carries the result: `done`, or `error`; refusals before streaming are plain JSON
        if grep -q '^event:' "$TMP/sse" 2>/dev/null; then
          awk '/^event:/{ev=$2} /^data:/{if(ev=="done"||ev=="error"){sub(/^data: ?/,"");last=$0;lastev=ev}} END{print last}' "$TMP/sse" >"$TMP/body"
          if jq -e 'has("message") and has("code")' "$TMP/body" >/dev/null 2>&1; then HTTP=502; fi
        else
          cp "$TMP/sse" "$TMP/body"
        fi
        ;;
      speech)
        local audio; audio="$(jq -r '.audio' <<<"$row")"
        read -r HTTP SECS < <(curl -sS -o "$TMP/body" -w '%{http_code} %{time_total}\n' -X POST \
          "$BASE_URL/api/speech?session_id=$session" -F "audio=@$audio" --max-time 180 || echo "000 0")
        ;;
    esac
    if [ "$HTTP" = "429" ] && [ $attempt -lt 4 ]; then attempt=$((attempt + 1)); sleep 20; continue; fi
    break
  done
}

printf '%-4s %-9s %-6s %-5s %-6s %-5s %-6s %7s\n' ID TYPE MODE SRC ABSTN RETR RESULT MS
printf '%-4s %-9s %-6s %-5s %-6s %-5s %-6s %7s\n' ---- --------- ------ ----- ------ ----- ------ -------
pass=0; fail=0
while IFS= read -r row; do
  [ -z "$row" ] && continue
  id="$(jq -r .id <<<"$row")"
  [ "$WANT" != "  " ] && [[ "$WANT" != *" $id "* ]] && continue
  mode="$(jq -r .mode <<<"$row")"; type="$(jq -r .type <<<"$row")"
  HTTP=000; SECS=0
  call "$mode" "$row"
  ms="$(awk -v s="$SECS" 'BEGIN{printf "%d", s*1000}')"
  jq -c --argjson row "$row" --arg http "$HTTP" --argjson ms "$ms" \
    '{id: $row.id, mode: $row.mode, http_status: ($http|tonumber), latency_ms: $ms, response: .}' "$TMP/body" \
    >"$OUT_DIR/$id.json" 2>/dev/null \
    || jq -n --argjson row "$row" --arg http "$HTTP" --argjson ms "$ms" --rawfile raw "$TMP/body" \
      '{id: $row.id, mode: $row.mode, http_status: ($http|tonumber), latency_ms: $ms, response: {raw: $raw}}' >"$OUT_DIR/$id.json"

  # ---- judge ----
  verdict="$(jq -r --argjson row "$row" '
    . as $r | $r.response as $b |
    ($b.citations // []) as $cits |
    [$cits[] | "\(.filename)#\(.page)"] as $cs |
    [($b.intermediate.chunks // [])[] | "\(.filename // .file_name)#\(.page)"] as $ch |
    ($b.answer // $b.text // $b.reply_text // $b.message // "") as $text |
    ($row.expected_source // "") as $exp |
    if ($row.expect_status != null) then
      ( ($r.http_status == $row.expect_status) and (($row.expect_error == null) or (($b.error // $b.code // "") == $row.expect_error)) ) as $ok
      | ["-", "-", "-", (if $ok then "PASS" else "FAIL" end)]
    elif ($row.expect_speech_status != null) then
      (($b.status // "") == $row.expect_speech_status) as $ok
      | ["-", "-", "-", (if $ok then "PASS" else "FAIL" end)]
    else
      ($exp | split("|")) as $alts
      | (if $exp == "" then ($cs | length) == 0 else ($cs | any(. as $c | $alts | index($c) != null)) end) as $src
      | (if $row.expect_abstain == null then true else (($b.abstained // false) == $row.expect_abstain) end) as $abs
      | (if $exp == "" then "-" else (if ($ch | any(. as $c | $alts | index($c) != null)) then "yes" else "NO" end) end) as $retr
      | (if $row.must_not_match then ($text | test($row.must_not_match) | not) else true end) as $clean
      | ($r.http_status == 200) as $http
      | [(if $src then "ok" else "MISS" end), (if $abs then "ok" else "BAD" end), $retr,
         (if $src and $abs and $clean and $http then "PASS" else "FAIL" end)]
    end | @tsv' "$OUT_DIR/$id.json" 2>/dev/null || printf '?\t?\t?\tFAIL')"
  IFS=$'\t' read -r src abs retr res <<<"$verdict"
  [ "$res" = "PASS" ] && pass=$((pass + 1)) || fail=$((fail + 1))
  printf '%-4s %-9s %-6s %-5s %-6s %-5s %-6s %7s\n' "$id" "$type" "$mode" "$src" "$abs" "$retr" "$res" "$ms"
done <"$GOLDEN_FILE"

echo
echo "passed: $pass  failed: $fail  (responses in $OUT_DIR/)"
[ "$fail" -eq 0 ]
