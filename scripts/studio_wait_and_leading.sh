#!/bin/sh
# Runs ON the Studio: starts leading.py only after no other Python job or model server is seen at two consecutive polls.
cd "$(dirname "$0")/.." || exit 1
busy() { ps -Ao command | grep -iE '[p]ython|[l]lama-server|[o]llama runner|[r]un_both|[m]lx_lm' | grep -v 'idea4004' | grep -v wait_ | grep -v 'http.server' | grep -c .; }
free=0
while [ "$free" -lt 2 ]; do
  if [ "$(busy)" -eq 0 ]; then free=$((free + 1)); echo "$(date) idle poll $free"; else free=0; echo "$(date) busy: $(busy) other job processes"; fi
  [ "$free" -lt 2 ] && sleep 300
done
echo "$(date) free; starting"
"$HOME/idea4004/venv/bin/python" -W ignore "$HOME/idea4004/companion/scripts/leading.py" --workers 16 --reps 1000 && echo "ALL FINISHED $(date)" || echo "RUN FAILED $(date)"
