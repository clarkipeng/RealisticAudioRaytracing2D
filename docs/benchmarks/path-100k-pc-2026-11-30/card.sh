#!/bin/bash
# One sample of every process on the card: WSL CUDA processes, then Windows processes. Unity.exe is mine (one job at a time).
date +%T
/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1 | sed 's/^/  wsl /'
/mnt/c/Windows/System32/nvidia-smi.exe 2>&1 | tr -d '\r' | grep -E '^\|\s+0\s+N/A\s+N/A' | awk '{print "  win", $5, $6, $7, $8, $9}'
