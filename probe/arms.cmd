a1	python -W ignore sc.py rounds3 cell=1 out=out.jsonl
a2	python -W ignore sc.py rounds3 cell=.5 out=out.jsonl
a3	python -W ignore sc.py three-soft cell=1 out=out.jsonl
a4	python -W ignore sc.py three-soft cell=.5 out=out.jsonl
a5	python -W ignore sc.py end,corners cell=1 out=out.jsonl
a6	python -W ignore sc.py end,corners cell=.5 out=out.jsonl
a7	python -W ignore sc.py flats-1e-4 cell=1 out=out.jsonl
a8	python -W ignore sc.py flats-1e-4 cell=.5 out=out.jsonl
a9	python -W ignore sc.py rounds-1e-2,rounds-1e-5 cell=1 out=out.jsonl
b1	python -W ignore sc.py rounds-1e-2,rounds-1e-5 cell=.5 out=out.jsonl
b2	python -W ignore sc.py post cell=.5 out=out.jsonl
b3	python -W ignore sc.py turn-100,box-100,ball-100,box,ball cell=1/.5 walls=1 out=out.jsonl
b4	python -W ignore sc.py turn-100,box-100 cell=.5 own=.5 out=out.jsonl
b5	python -W ignore sc.py turn-100,box-100 cell=.5 lays=2 out=out.jsonl
b6	python -W ignore sc.py turn-100,box-100 cell=1/.5 l1=.125 out=out.jsonl
b7	python -W ignore sc.py turn-100,box-100 cell=1/.5 l1=.5 out=out.jsonl
c1	python -W ignore sc.py sheet,swim,swim-thin,hairpin,hairpin-stiff cell=1/.5 wall=.5 out=out.jsonl
c2	python -W ignore sc.py sheet,swim,swim-thin,hairpin,hairpin-stiff cell=1/.5 wall=.25 out=out.jsonl
