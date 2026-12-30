m_f0	python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=5 top=5 under=0 h=2/3 tag=m_f0
m_f3	python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=5 top=5 under=3 h=2/3 tag=m_f3
m03_f0	python -W ignore run4.py two-1-1-0.03-0 n=7 top=7 under=0 h=2/3 tag=m03_f0
m03_f3	python -W ignore run4.py two-1-1-0.03-0 n=7 top=7 under=3 h=2/3 tag=m03_f3
m_sht	python -W ignore score3.py fc3d.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=.67 lift=1 out=res.jsonl && python -W ignore score3.py fc3d.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=.67 lift=1 under=3 count=0 out=res.jsonl
m_box	python -W ignore score3.py fc3d.py scenes3/box3.json cell=.67 lift=1 out=res.jsonl && python -W ignore score3.py fc3d.py scenes3/box3.json cell=.67 lift=1 under=3 count=0 out=res.jsonl
