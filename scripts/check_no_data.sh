#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Pre-commit safety gate.
#
# This repository must contain CODE ONLY. The underlying Neuropixels recordings
# are unpublished thesis data and must never be committed, nor may real lab
# paths or animal identifiers leak into the public history.
#
# Run before every commit:   bash scripts/check_no_data.sh
# Exits non-zero if anything suspicious is staged.
# ---------------------------------------------------------------------------
set -uo pipefail

fail=0
staged=$(git diff --cached --name-only --diff-filter=ACMR)

if [ -z "$staged" ]; then
    echo "Nothing staged."
    exit 0
fi

echo "=== Staged files ==="
echo "$staged"
echo

# --- 1. Data / binary file extensions -------------------------------------
echo "=== [1/4] Data files ==="
data_hits=$(echo "$staged" | grep -iE '\.(npy|npz|pkl|pickle|h5|hdf5|mat|bin|dat|tsv|csv)$' || true)
if [ -n "$data_hits" ]; then
    echo "FAIL — data files staged:"
    echo "$data_hits" | sed 's/^/    /'
    fail=1
else
    echo "OK — no data files staged."
fi
echo

# --- 2. Figures (except the data-free schematics) -------------------------
echo "=== [2/4] Figures ==="
fig_hits=$(echo "$staged" | grep -iE '\.(png|pdf|svg|eps|tif|tiff)$' | grep -v '^docs/figures/' || true)
if [ -n "$fig_hits" ]; then
    echo "FAIL — figures staged outside docs/figures/ (may be made from real data):"
    echo "$fig_hits" | sed 's/^/    /'
    fail=1
else
    echo "OK — only docs/figures/ schematics (contain no data)."
fi
echo

# --- 3. Real paths, animal IDs, personal names in staged CONTENT ----------
#
# Scanned CASE-SENSITIVELY and with word boundaries. A case-insensitive scan
# matches "Trie(d:\)n" inside the string "Tried:\n" and fires on innocent code;
# a gate that cries wolf gets ignored, which is worse than no gate.
# This script is excluded from its own content scan (it necessarily contains
# the very patterns it looks for).
echo "=== [3/4] Sensitive strings in content ==="
paths='(^|[^A-Za-z])[A-Z]:[\\/]|/mnt/[a-z]/(oren|users)|\bAnanM\b|\bOM[0-9]\b'
diff_body=$(git diff --cached -U0 -- . ':(exclude)scripts/check_no_data.sh' \
            | grep -E "^\+" | grep -v "^+++" || true)
content_hits=$(echo "$diff_body" | grep -nE "$paths" || true)
if [ -n "$content_hits" ]; then
    echo "FAIL — lab paths, personal paths, or animal IDs in staged content:"
    echo "$content_hits" | sed 's/^/    /' | head -30
    fail=1
else
    echo "OK — no lab paths, personal paths, or animal IDs."
fi
echo

# --- 4. Credentials --------------------------------------------------------
#
# Requires an assignment to a QUOTED literal, so that identifiers which merely
# contain a trigger word do not fire — e.g. the transformer's `cls_token =
# nn.Parameter(...)` is not a credential.
echo "=== [4/4] Credentials ==="
cred='(^|[^A-Za-z_])(api[_-]?key|secret|passwd|password|access[_-]?token|auth[_-]?token)[[:alnum:]_]*[[:space:]]*[:=][[:space:]]*["'"'"'][^"'"'"']'
cred_hits=$(echo "$diff_body" | grep -inE "$cred" || true)
key_hits=$(echo "$diff_body" | grep -nE "BEGIN [A-Z ]*PRIVATE KEY" || true)
if [ -n "$cred_hits" ] || [ -n "$key_hits" ]; then
    echo "FAIL — possible credentials:"
    { [ -n "$cred_hits" ] && echo "$cred_hits"; [ -n "$key_hits" ] && echo "$key_hits"; } \
        | sed 's/^/    /' | head -10
    fail=1
else
    echo "OK — no credentials."
fi
echo

# --- verdict ---------------------------------------------------------------
if [ "$fail" -ne 0 ]; then
    echo "=========================================="
    echo "  BLOCKED — do not commit. Fix the above."
    echo "=========================================="
    exit 1
fi

echo "=========================================="
echo "  PASS — safe to commit (code only)."
echo "=========================================="
exit 0
