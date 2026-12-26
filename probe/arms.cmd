disc3-a	mkdir -p out && python score.py out/r.jsonl cases.json disc3 "{'turns':0.2}" "{'turns':0.2,'n':48,'spt':120}" "{'turns':0.2,'rule':'LEV'}"
box1-l	mkdir -p out && python lb.py out/r.jsonl cases.json box1 N=256 && python lb.py out/r.jsonl cases.json disc0 N=256
