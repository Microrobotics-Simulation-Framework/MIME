n0k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut m:b:0:3 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut m:b:0:3
n0d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut m:b:0:3 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut m:b:0:3
n0l	mkdir -p out && python -W ignore leaf.py m:b:0:3 4.552168845516924e-08
n1k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut b:ed:1:1e-10 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut b:ed:1:1e-10
n1d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut b:ed:1:1e-10 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut b:ed:1:1e-10
n1l	mkdir -p out && python -W ignore leaf.py b:ed:1:1e-10 5.268503889255921e-08
n2k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut x:p14_0.01 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut x:p14_0.01
n2d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut x:p14_0.01 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut x:p14_0.01
n2l	mkdir -p out && python -W ignore leaf.py x:p14_0.01 6.418772329831809e-08
n3k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut b:vi:1:1e-10 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut b:vi:1:1e-10
n3d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut b:vi:1:1e-10 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut b:vi:1:1e-10
n3l	mkdir -p out && python -W ignore leaf.py b:vi:1:1e-10 6.47374521036824e-09
n4k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut s:d5s1:3 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut s:d5s1:3
n4d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut s:d5s1:3 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut s:d5s1:3
n4l	mkdir -p out && python -W ignore leaf.py s:d5s1:3 8.431582045901352e-11
n5k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:3 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:3
n5d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:3 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:3
n5l	mkdir -p out && python -W ignore leaf.py f:3 5.547680081446468e-08
n6k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:10 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:10
n6d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:10 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:10
n6l	mkdir -p out && python -W ignore leaf.py f:10 1.6462474529395418e-08
n7k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:18 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:18
n7d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:18 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:18
n7l	mkdir -p out && python -W ignore leaf.py f:18 8.203263737255483e-08
n8k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:34 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:34
n8d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:34 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:34
n8l	mkdir -p out && python -W ignore leaf.py f:34 1.6049779449248035e-08
c0k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:0 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:0
c0d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:0 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:0
c1k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:1 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:1
c1d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:1 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:1
c2k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:21 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:21
c2d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:21 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:21
c3k	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 more=0 pert=0 arms=cut f:41 && python -W ignore sep.py out/a.jsonl kcut=1e-15 more=0 pert=0 arms=cut f:41
c3d	mkdir -p out && python -W ignore sep.py out/a.jsonl fix=diff more=0 pert=0 arms=cut f:41 && python -W ignore sep.py out/a.jsonl mark=1e-15 more=0 pert=0 arms=cut f:41
