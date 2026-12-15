#!/usr/bin/env bash
# Local PostgreSQL backup with retention. Run from the project environment:   bash infrastructure/deploy/backup.sh
#   BACKUP_DIR   where dumps go            (default /var/backups/edi)
#   KEEP         how many dumps to keep    (default 14)
# Cron (daily 02:30):   30 2 * * * /path/to/project/infrastructure/deploy/backup.sh >> /var/log/edi-backup.log 2>&1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/edi}"
KEEP="${KEEP:-14}"
case "$KEEP" in ''|*[!0-9]*) echo "KEEP must be a whole number" >&2; exit 2;; esac
[ "$KEEP" -ge 1 ] || { echo "KEEP must be at least 1" >&2; exit 2; }

COMPOSE=(docker compose --env-file "$ROOT/infrastructure/.env" -f "$ROOT/infrastructure/docker-compose.yml")
STAMP="$(date +%Y-%m-%d_%H%M%S)"
OUT="$BACKUP_DIR/edi_$STAMP.dump"

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

# Dump INSIDE the container and copy the file out: no shell redirect that could alter the bytes.
"${COMPOSE[@]}" exec -T postgres pg_dump -U edi_user -d edi -Fc -f /tmp/edi.dump
"${COMPOSE[@]}" cp postgres:/tmp/edi.dump "$OUT"
"${COMPOSE[@]}" exec -T postgres rm -f /tmp/edi.dump

# Cheap integrity check: pg_restore must be able to read the table of contents. (It does not replace a test restore.)
"${COMPOSE[@]}" cp "$OUT" postgres:/tmp/check.dump
if ! "${COMPOSE[@]}" exec -T postgres pg_restore --list /tmp/check.dump > /dev/null; then
  echo "BACKUP FAILED INTEGRITY CHECK: $OUT" >&2
  rm -f "$OUT"
  exit 1
fi
"${COMPOSE[@]}" exec -T postgres rm -f /tmp/check.dump

# Retention: keep the newest $KEEP dumps (names sort by time).
# shellcheck disable=SC2012
ls -1 "$BACKUP_DIR"/edi_*.dump | sort -r | tail -n +"$((KEEP + 1))" | while read -r old; do rm -f -- "$old"; done

KEPT="$(find "$BACKUP_DIR" -maxdepth 1 -name 'edi_*.dump' | wc -l)"
echo "$(date -Is) backup ok: $OUT ($(wc -c < "$OUT") bytes), kept $KEPT"
