# usage: serve.sh BIN MODEL PORT THREADS LOG [extra args...]   starts llama-server in the background, waits until /health is ok
BIN=$1; M=$2; PORT=$3; T=$4; LOG=$5; shift 5
"$BIN" -m "$M" --port $PORT -t $T -tb $T -c 4096 -np 1 --no-webui "$@" > "$LOG" 2>&1 &
echo $! > "$LOG.pid"
for i in $(seq 1 120); do curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && { echo "ready after ${i}s"; exit 0; }; sleep 1; done
echo "NOT READY"; tail -20 "$LOG"; exit 1
