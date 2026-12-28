#!/bin/sh
# Runs ON the Studio: waits until no other Python job or model server is running at two consecutive polls, then runs the grid.
# start with: nohup caffeinate -s -i sh studio_wait_and_run.sh > ../results/run.log 2>&1 &
cd "$(dirname "$0")" || exit 1
busy() { ps -Ao command | grep -iE '[p]ython|[l]lama-server|[r]un_both|[m]lx_lm' | grep -v 'idea4004' | grep -v wait_ | grep -v 'http.server' | grep -c .; }
free=0
while [ "$free" -lt 2 ]; do
  if [ "$(busy)" -eq 0 ]; then free=$((free + 1)); else free=0; echo "$(date) busy: $(busy) other job processes"; fi
  [ "$free" -lt 2 ] && sleep 300
done
echo "$(date) free; starting on $(hostname)"
[ -x "$HOME/idea4004/venv/bin/python" ] || { python3 -m venv "$HOME/idea4004/venv" && "$HOME/idea4004/venv/bin/pip" -q install -r ../requirements-run.txt; }
PY="$HOME/idea4004/venv/bin/python" WORKERS=16 sh run_all.sh && echo "ALL FINISHED $(date)" || echo "RUN FAILED $(date)"
