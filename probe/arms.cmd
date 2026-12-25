x00	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut b:ed:1:1e-3@0.0005 m:c:14:4@0.0005 f:44@0.001
x01	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut b:ed:6:1e-6@0.0005 m:c:17:4@0.0005 f:49@0.001
x02	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut b:vi:1:1e-6@0.0005 m:c:21:4@0.0005 f:58@0.001
x03	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut f:10@0.0005 b:ed:1:1e-3@0.001 m:c:14:4@0.001
x04	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut f:18@0.0005 b:ed:6:1e-6@0.001 m:c:17:4@0.001
x05	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut f:44@0.0005 b:vi:1:1e-6@0.001 m:c:21:4@0.001
x06	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut f:49@0.0005 f:10@0.001
x07	mkdir -p out && python -W ignore sep.py out/a.jsonl kcut=1e-13 mark=1e-15 more=0 pert=0 arms=cut f:58@0.0005 f:18@0.001
