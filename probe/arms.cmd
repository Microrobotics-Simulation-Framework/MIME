c_tilt	python -W ignore score3.py fc3d.py scenes3/tilt3.json cell=1 lift=1 out=res.jsonl
c_tilt3	python -W ignore score3.py fc3d.py scenes3/tilt3.json cell=1 lift=1 under=3 count=0 out=res.jsonl
c_tilt1	python -W ignore score3.py fc3d.py scenes3/tilt3.json cell=1 lift=1 under=1 count=0 out=res.jsonl
c_box	python -W ignore score3.py fc3d.py scenes3/box3.json cell=1 lift=1 out=res.jsonl
c_box3	python -W ignore score3.py fc3d.py scenes3/box3.json cell=1 lift=1 under=3 out=res.jsonl
r_box	python -W ignore score3.py frc3.py scenes3/box3.json cell=1 lift=1 out=res.jsonl
r_tilt	python -W ignore score3.py frc3.py scenes3/tilt3.json cell=1 lift=1 out=res.jsonl
c_two3	python -W ignore run4.py two-100-10-0.03-0 n=6 top=6 under=3 tag=x03_u3
c_sheet4	python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=6 top=6 under=0 tag=s4_u0 && python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=6 top=6 under=1 tag=s4_u1 && python -W ignore run4.py sheet-10000-0.05-3.0-0.1-0 n=6 top=6 under=3 tag=s4_u3
