#!/bin/bash
cd "$(dirname "$0")"
pkill -f "python client.py" 2>/dev/null
sleep 1
setsid nohup .venv/bin/python client.py > client.log 2>&1 < /dev/null &
sleep 5
tail -3 client.log
