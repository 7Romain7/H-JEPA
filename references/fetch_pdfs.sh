#!/usr/bin/env bash
# Download local PDF copies of the reference papers into references/paper/<slug>/<slug>.pdf.
# PDFs are gitignored (see references/paper/.gitignore).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/paper" && pwd)"

declare -A PAPERS=(
  [value-guided-jepa]="2601.00844"
  [temporal-straightening]="2603.12231"
  [le-wm]="2603.19312"
  [h-jepa]="2610.06805"
  [td-jepa]="2510.00739"
  [td-mpc2]="2310.16828"
  [svreg]="2611.35007"
  [configwm]="2610.27914"
  [hilp]="2402.15567"
  [ogbench]="2410.20092"
  [qrl]="2304.01203"
  [crl]="2206.07568"
  [rankme]="2210.02885"
  [trm]="2605.22164"
  [temporal-distance-jepa]="2607.25337"
  [monotone-planning-costs]="2608.09073"
  [arc-bench]="2609.05461"
  [anygoal]="2610.26844"
)

for slug in "${!PAPERS[@]}"; do
  id="${PAPERS[$slug]}"
  dir="$ROOT/$slug"
  pdf="$dir/$slug.pdf"
  mkdir -p "$dir"
  if [ -s "$pdf" ]; then
    echo "ok (cached): $slug ($id)"
    continue
  fi
  echo "downloading: $slug (arXiv:$id)"
  curl -sfL "https://arxiv.org/pdf/${id}.pdf" -o "$pdf.tmp" && mv "$pdf.tmp" "$pdf" \
    || echo "WARN: failed to fetch $slug ($id)" >&2
done
