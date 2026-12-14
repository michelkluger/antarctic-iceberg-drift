#!/usr/bin/env bash
O='C:/Users/miche/iceberg-drift/out/forces'
until [ -f "$O/FINAL_DONE" ]; do sleep 60; done
sleep 1200
[ -f "$O/NO_AUTO_SLEEP3" ] || powershell -NoProfile -ExecutionPolicy Bypass -File 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/sleep_pc.ps1'
