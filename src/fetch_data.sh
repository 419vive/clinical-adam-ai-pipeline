#!/usr/bin/env bash
# Fetch public CDISC pilot SDTM input + reference ADaM. Requires GitHub CLI (gh) authenticated.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/sdtm data/adam_reference

echo "Fetching SDTM (CDISCPILOT01) from phuse-org/phuse-scripts ..."
for f in dm ex ds ae sv suppdm suppae vs; do
  url=$(gh api "repos/phuse-org/phuse-scripts/contents/data/sdtm/cdiscpilot01/$f.xpt" --jq .download_url)
  curl -sL "$url" -o "data/sdtm/$f.xpt" && echo "  data/sdtm/$f.xpt"
done

echo "Fetching reference ADaM from RConsortium/submissions-pilot1 ..."
for f in adsl adae; do
  url=$(gh api "repos/RConsortium/submissions-pilot1/contents/adam/$f.xpt" --jq .download_url)
  curl -sL "$url" -o "data/adam_reference/$f.xpt" && echo "  data/adam_reference/$f.xpt"
done

echo "Done."
