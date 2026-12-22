#!/bin/bash
# Lanca a Parte II com REINICIO PERIODICO: o tempo por dobra cresce dentro de um mesmo processo (medido em 2026-11-15),
# entao cada processo e encerrado a cada CICLO segundos e relancado; o executor retoma da ultima dobra integra.
# Parar tudo: touch saida/logs/PARAR  (ou: pkill -f lancar2-trabalhador; pkill -f "rodar.py --series-indice")
cd "$(dirname "$0")"; mkdir -p saida/logs; rm -f saida/logs/PARAR
CICLO=${CICLO:-360}
R="uv run --no-project --python 3.11 --with-requirements requirements-parte-ii.txt python rodar.py"
trabalhador() {  # $1 = indice; argumento extra identifica o processo: lancar2-trabalhador
  for modo in "" "--expansiva"; do
    while [ ! -e saida/logs/PARAR ]; do
      $R --series-indice $1 --de 10 $modo >> saida/logs/proc-$1.log 2>&1 &
      p=$!; t=0
      while kill -0 $p 2>/dev/null && [ $t -lt $CICLO ] && [ ! -e saida/logs/PARAR ]; do sleep 5; t=$((t+5)); done
      if kill -0 $p 2>/dev/null; then pkill -P $p 2>/dev/null; kill $p 2>/dev/null; wait $p 2>/dev/null; echo "CICLO-reinicio $(date -u +%FT%TZ)" >> saida/logs/proc-$1.log
      else wait $p; rc=$?; echo "SAIDA-$rc modo=[$modo] $(date -u +%FT%TZ)" >> saida/logs/proc-$1.log; [ $rc -eq 0 ] && break; sleep 10; fi
    done
  done
  [ -e saida/logs/PARAR ] || echo "FIM-0" >> saida/logs/proc-$1.log
}
for i in 0 1 2 3 4 5 6 7 8 9; do
  ( exec -a lancar2-trabalhador bash -c "$(declare -f trabalhador); CICLO=$CICLO; R='$R'; trabalhador $i" ) > /dev/null 2>&1 &
done
nohup caffeinate -i -w $$ >/dev/null 2>&1 &
date -u +"lancar2 em %Y-%m-%dT%H:%M:%SZ ciclo=$CICLO" >> saida/logs/lancamentos.txt
wait
