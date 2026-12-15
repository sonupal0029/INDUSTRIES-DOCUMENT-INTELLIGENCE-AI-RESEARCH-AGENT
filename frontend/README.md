# Document Intelligence dashboard (Phase 13)

React + TypeScript + Vite. Talks to the FastAPI backend. Pages: Documents, Ask (streaming answer or Agent), Compare, Reports (downloads + saved copies), History.

## Run (PowerShell)
    cd frontend
    npm install
    copy .env.example .env        # optional: change VITE_API_BASE_URL
    npm run dev                   # http://localhost:5173  (the backend's CORS_ORIGINS must contain exactly this)

Backend side (in `backend/`): set `API_KEYS=your-long-random-key:workspace-name` in `.env`, then
`uvicorn app.main:create_app --factory --port 8000`. Type the same key into the dashboard. The key is NOT stored in any file.

## Checks
    npm test                      # unit + component tests (use recorded real backend responses in tests/fixtures)
    npm run typecheck
    npm run build
    # against a real backend (uploads a tiny file, deletes it again):
    $env:EDI_LIVE_URL="http://localhost:8000"; $env:EDI_LIVE_KEY="your-key"; npm test
    # real browser (needs: pip install playwright; playwright install chromium; backend + npm run dev running):
    python e2e/browser_check.py   --api http://localhost:8000 --key your-key --file ..\data\sample_documents\vendor_agreement_2025.pdf   # connect + documents
    python e2e/browser_check_b.py --api http://localhost:8000 --key your-key --dir  ..\data\sample_documents                               # ask, agent, compare, reports, history
