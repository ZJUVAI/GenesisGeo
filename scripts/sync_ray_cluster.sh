#!/usr/bin/env bash
# Sync Python source & scripts from server-h to the 5 remote Ray worker containers.
# Preserves each container's locally built src/newclid/DDAR/build/DDAR*.so (critical for server-f).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAR_TMP="/tmp/genesisgeo_code_sync_$$.tar.gz"
trap 'rm -f "$TAR_TMP"' EXIT

cd "$REPO_ROOT"
tar -czf "$TAR_TMP" \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.so' \
  --exclude='src/newclid/DDAR/build' \
  src scripts pyproject.toml

sync_host() {
  local host="$1"
  if [ "$host" = "server-b" ]; then
    scp -q -o ConnectTimeout=10 "$TAR_TMP" "$host:/tmp/genesisgeo_sync.tar.gz"
    ssh -o ConnectTimeout=10 "$host" \
      "sudo -n bash -c 'docker cp /tmp/genesisgeo_sync.tar.gz genesis:/tmp/genesisgeo_sync.tar.gz && docker exec genesis tar -xzf /tmp/genesisgeo_sync.tar.gz -C /workspace && docker exec genesis rm -f /tmp/genesisgeo_sync.tar.gz && rm -f /tmp/genesisgeo_sync.tar.gz'" \
      >/dev/null 2>&1
  else
    ssh -o ConnectTimeout=10 "$host" \
      "docker exec -i genesis tar -xzf - -C /workspace" < "$TAR_TMP"
  fi
  echo "Synced $host"
}

pids=()
for h in server-g server-a server-b server-f server-c; do
  sync_host "$h" &
  pids+=($!)
done

for p in "${pids[@]}"; do
  wait "$p"
done
echo "All 5 remote Ray containers synced."
