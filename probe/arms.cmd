v-two-12	python gr.py kind=two n=12 gap=0.05 modes=full only=base,E0,V22,V44,V42,E0+V22,E0+V44,E0+V42,MG4,MG4+V44 && python diag.py kind=two n=12 out=out.jsonl
v-two-16	python gr.py kind=two n=16 gap=0.05 modes=full only=base,E0,V22,V44,V42,E0+V22,E0+V44,E0+V42,MG4,MG4+V44 && python diag.py kind=two n=16 out=out.jsonl
v-ring2-12	python gr.py kind=ring2 n=12 gap=0.05 modes=full only=base,E0,V22,V44,V42,E0+V22,E0+V44,E0+V42,MG4,MG4+V44 && python diag.py kind=ring2 n=12 out=out.jsonl
v-ring2-16	python gr.py kind=ring2 n=16 gap=0.05 modes=full only=base,E0,V22,V44,V42,E0+V22,E0+V44,E0+V42,MG4,MG4+V44 && python diag.py kind=ring2 n=16 out=out.jsonl
v-two-8	python gr.py kind=two n=8 gap=0.05 modes=full only=base,E0,V22,V44,V42,E0+V22,E0+V44,E0+V42,MG4,MG4+V44 && python diag.py kind=two n=8 out=out.jsonl
