#!/bin/bash
# Start the PQC demo server (PC side). Web UI: http://<PC-IP>:8770/
cd "$(dirname "$0")"
exec ../.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8770
