#!/bin/bash
# One sample of the card: the whole card's utilisation, then every process on it: WSL CUDA processes (WSL's pmon lists none),
# then Windows processes with their sm% from `nvidia-smi pmon` (Windows reports "-" when the driver gives no per-process share).
nv=/mnt/c/Windows/System32/nvidia-smi.exe
echo "$(date +%T) card $($nv --query-gpu=utilization.gpu --format=csv,noheader | tr -d '\r')"
/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1 | sed 's/^/  wsl /'
$nv pmon -c 1 -s u 2>&1 | tr -d '\r' | awk '!/^#/ && $2 != "-" {print "  win", $2, $3, "sm", $4, $NF}'
