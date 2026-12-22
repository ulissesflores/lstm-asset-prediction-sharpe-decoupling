#!/bin/bash
# Lanca a Parte II: 10 processos (um por grupo de series), cada um faz a janela movel e depois a expansiva.
# Retomavel: rodar de novo continua da ultima dobra integra. Parar: pkill -f "rodar.py --series-indice"
cd "$(dirname "$0")"; mkdir -p saida/logs
for i in 0 1 2 3 4 5 6 7 8 9; do
  nohup caffeinate -i sh -c "uv run --no-project --python 3.11 --with-requirements requirements-parte-ii.txt python rodar.py --series-indice $i --de 10 && uv run --no-project --python 3.11 --with-requirements requirements-parte-ii.txt python rodar.py --series-indice $i --de 10 --expansiva; echo FIM-\$?" > saida/logs/proc-$i.log 2>&1 &
  echo $! >> saida/logs/pids.txt
done
date -u +"lancado em %Y-%m-%dT%H:%M:%SZ" >> saida/logs/lancamentos.txt
