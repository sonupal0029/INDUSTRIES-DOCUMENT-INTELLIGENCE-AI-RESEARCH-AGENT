# Operations: backups, logs, metrics (Phase 15, Part B)

All commands: PowerShell, from the project root. `$C` is just a shortcut for the compose command.
```powershell
$C = "docker compose --env-file infrastructure/.env -f infrastructure/docker-compose.yml"
```

## 1. Backup the database
What is stored in PostgreSQL: documents, page text, Q&A history, reports. What is NOT: your `.env` (API keys, passwords: keep it somewhere safe, separately) and the search index (rebuilt automatically at every backend start).

```powershell
New-Item -ItemType Directory -Force backups | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
Invoke-Expression "$C exec -T postgres pg_dump -U edi_user -d edi -Fc -f /tmp/edi.dump"
Invoke-Expression "$C cp postgres:/tmp/edi.dump backups/edi_$stamp.dump"
```
**Do not use `pg_dump ... > file` in Windows PowerShell.** Its `>` re-encodes the bytes and silently corrupts a binary dump. Writing the file inside the container and copying it out avoids that.

## 2. Restore (isolated scratch stack)

Never restore into your live database when testing. Use a separate Compose project and volume.

```powershell
$dump = (Resolve-Path "backups\YOUR_BACKUP_FILENAME.dump").Path
$restorePassword = [guid]::NewGuid().ToString("N")
$apiKey = [guid]::NewGuid().ToString("N")
$scratchEnv = "infrastructure\.env.restore-test"
"POSTGRES_PASSWORD=$restorePassword", "API_KEYS=${apiKey}:restore-test", "WEB_PORT=18080", "LLM_PROVIDER=none", "OCR_ENABLED=false" | Set-Content -Path $scratchEnv -Encoding ascii
$R = "docker compose -p edi-restore-test --env-file $scratchEnv -f infrastructure/docker-compose.yml"
Invoke-Expression "$R up -d --wait"
Invoke-Expression "$R stop backend"
Invoke-Expression "$R cp `"$dump`" postgres:/tmp/restore.dump"
Invoke-Expression "$R exec -T postgres pg_restore -U edi_user -d edi --clean --if-exists /tmp/restore.dump"
Invoke-Expression "$R start backend"
Invoke-Expression "$R ps"
Invoke-Expression "$R logs --tail 100 backend"

# After verification, remove ONLY the scratch stack:
# Invoke-Expression "$R down -v"
# Remove-Item $scratchEnv
```

The scratch stack has its own PostgreSQL volume and uses port 18080. Replace YOUR_BACKUP_FILENAME with an actual backup filename. Keep the scratch environment file until verification is complete.

## 3. Logs
```powershell
Invoke-Expression "$C logs -f backend"
```
One line per request: `request id=... method=GET route=/api/v1/documents status=200 ms=12.3`. It holds the route template only: no query string, no key, no document name. The same `id` is returned to the client as `X-Request-ID` (and shown in error messages), so a user report can be matched to a log line. Health checks are deliberately not logged.

## 4. Metrics
`/metrics` exists only inside the private network (nginx answers 404 for it publicly). To look at it:
```powershell
Invoke-Expression "$C exec backend python -c `"import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode())`""
```
Series: `edi_http_requests_total{method,route,status}`, `edi_http_request_duration_seconds` (histogram), `edi_build_info{version}`. Everything resets when the backend restarts (they are counters in memory).

Worth alerting on once you run Prometheus (not included): a rising share of `status=~"5.."`; p95 latency above what you measured in Phase 14; a burst of `status="401"` (someone guessing keys).
