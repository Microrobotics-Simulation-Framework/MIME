n0	mkdir -p out && python -W ignore sep.py out/a.jsonl m:b:0:3
n0m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 m:b:0:3 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 m:b:0:3
n1	mkdir -p out && python -W ignore sep.py out/a.jsonl b:ed:1:1e-10
n1m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 b:ed:1:1e-10 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 b:ed:1:1e-10
n2	mkdir -p out && python -W ignore sep.py out/a.jsonl x:p14_0.01
n2m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 x:p14_0.01 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 x:p14_0.01
n3	mkdir -p out && python -W ignore sep.py out/a.jsonl b:vi:1:1e-10
n3m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 b:vi:1:1e-10 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 b:vi:1:1e-10
n4	mkdir -p out && python -W ignore sep.py out/a.jsonl s:d5s1:3
n4m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 s:d5s1:3 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 s:d5s1:3
n5	mkdir -p out && python -W ignore sep.py out/a.jsonl f:3
n5m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:3 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:3
n6	mkdir -p out && python -W ignore sep.py out/a.jsonl f:10
n6m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:10 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:10
n7	mkdir -p out && python -W ignore sep.py out/a.jsonl f:18
n7m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:18 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:18
n8	mkdir -p out && python -W ignore sep.py out/a.jsonl f:34
n8m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:34 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:34
c0	mkdir -p out && python -W ignore sep.py out/a.jsonl f:0
c0m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:0 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:0
c1	mkdir -p out && python -W ignore sep.py out/a.jsonl f:1
c1m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:1 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:1
c2	mkdir -p out && python -W ignore sep.py out/a.jsonl f:21
c2m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:21 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:21
c3	mkdir -p out && python -W ignore sep.py out/a.jsonl f:41
c3m	mkdir -p out && python -W ignore sep.py out/a.jsonl tf=1 loop=0 pert=0 f:41 && python -W ignore sep.py out/a.jsonl tf=2 loop=0 pert=0 f:41
