n_blk	python -W ignore score3.py fc3d.py scenes3/block-100-0.35-0.json cell=1 lift=1 out=res.jsonl
u_blk	python -W ignore score3.py fc3d.py scenes3/block-100-0.35-0.json cell=1 lift=1 under=3 out=res.jsonl
n_sht	python -W ignore score3.py fc3d.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=1 lift=1 out=res.jsonl
u_sht	python -W ignore score3.py fc3d.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=1 lift=1 under=3 out=res.jsonl
n_p1	python -W ignore score3.py fc3d.py scenes3/press-100-0.1-0.json cell=1 lift=1 out=res.jsonl
u_p1	python -W ignore score3.py fc3d.py scenes3/press-100-0.1-0.json cell=1 lift=1 under=3 out=res.jsonl
n_p03	python -W ignore score3.py fc3d.py scenes3/press-100-0.03-0.json cell=1 lift=1 out=res.jsonl
u_p03	python -W ignore score3.py fc3d.py scenes3/press-100-0.03-0.json cell=1 lift=1 under=3 out=res.jsonl
f_tilt	python -W ignore score3.py fc3d.py scenes3/tilt3.json cell=.67 lift=1 out=res.jsonl
f_box	python -W ignore score3.py fc3d.py scenes3/box3.json cell=.67 lift=1 out=res.jsonl
f_sht	python -W ignore score3.py fc3d.py scenes3/sheet-100-0.1-3.0-0.1-0.json cell=.67 lift=1 out=res.jsonl
f_p03	python -W ignore score3.py fc3d.py scenes3/press-100-0.03-0.json cell=.67 lift=1 out=res.jsonl
l_tilt	python -W ignore score3.py fc3d.py scenes3/tilt3.json cell=1 lift=10/.1 count=0 out=res.jsonl
