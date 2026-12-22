#!/usr/bin/env bash
set -euo pipefail

source=contrib/ci/requirements.in
lock=contrib/ci/requirements.txt

pins() {
    sed -nE 's/^([[:alnum:]][^[:space:]]*==[^[:space:]]+).*/\1/p' "$1" | sort
}

direct=$(pins "$source")
locked=$(pins "$lock")
missing_pins=$(comm -23 <(printf '%s\n' "$direct") <(printf '%s\n' "$locked"))
if [[ -n "$missing_pins" ]]; then
    printf 'Regenerate the lock for these pins:\n%s\n' "$missing_pins" >&2
    exit 1
fi
if ! grep -Eq '^torch==[^[:space:]+]+\+cpu([[:space:]]|$)' "$lock"; then
    echo 'The lock must pin the CPU build of PyTorch.' >&2
    exit 1
fi

audit_input=$(mktemp)
trap 'rm -f "$audit_input"' EXIT

# PyPI lists advisories under the public PyTorch version.
sed -E 's/^(torch==[^[:space:]+]+)\+cpu([[:space:]]|$)/\1\2/' "$lock" > "$audit_input"
python -m pip_audit --strict --disable-pip --require-hashes -r "$audit_input" "$@"
