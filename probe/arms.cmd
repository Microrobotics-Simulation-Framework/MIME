v0	python -W ignore soft3.py scenes3/block-100-0.35-0.json ne=5000/9000/15000; python -W ignore soft3.py scenes3/cut-block.json ne=5000/9000/15000
v1	python -W ignore soft3.py scenes3/press-100-0.1-0.json ne=5000/9000/15000; python -W ignore soft3.py scenes3/press-100-0.03-0.json ne=5000/9000/15000
v2	python -W ignore soft3.py scenes3/sheet-100-0.1-3.0-0.1-0.json ne=5000/9000/15000
v3	python -W ignore soft3.py scenes3/cant-10000-0.json ne=5000/9000/15000
v4	python -W ignore soft3.py scenes3/cut-tilt3.json ne=5000/9000/15000
v5	python -W ignore soft3.py scenes3/cut-tilt3-dense.json ne=5000/9000/15000
v6	python -W ignore soft3.py scenes3/one-block.json ne=5000/9000/15000
f0	python -W ignore soft3.py scenes3/block-1.json ne=5000/9000/15000
f1	python -W ignore soft3.py scenes3/block-2.json ne=5000/9000/15000
f2	python -W ignore soft3.py scenes3/sheet-1.json ne=5000/9000/15000
f3	python -W ignore soft3.py scenes3/sheet-2.json ne=5000/9000/15000
f4	python -W ignore soft3.py scenes3/low-2.json ne=5000/9000/15000
f5	python -W ignore soft3.py scenes3/low-3.json ne=5000/9000/15000
f6	python -W ignore soft3.py scenes3/joined-2.json ne=5000/9000/15000
f7	python -W ignore soft3.py scenes3/joined-3.json ne=5000/9000/15000
f8	python -W ignore soft3.py scenes3/press-1.json ne=5000/9000/15000
f9	python -W ignore soft3.py scenes3/press-2.json ne=5000/9000/15000
p0	python -W ignore soft3.py scenes3/joined-1.json ne=8000 loose=.05; python -W ignore soft3.py scenes3/joined-1.json ne=8000 stiff=2
p1	python -W ignore soft3.py scenes3/low-2.json scenes3/press-2.json ne=8000 film=3; python -W ignore soft3.py scenes3/joined-1.json ne=15000
