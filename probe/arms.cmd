r6l_x64l	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=64 set=Lay
r6l_x64s	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=64 set=split
r6l_x64a	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=64 set=splitall
r6l_x64r	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=64 ratio=2
r6l_x64t	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=64 top=1.01
r6l_x128l	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 set=Lay
r6l_x128s	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 set=split
r6l_x128a	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 set=splitall
r6l_x128r	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 ratio=2
r6l_x128t	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 top=1.01
r6l_x128u	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 ridge=1e-11
r6l_x128v	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 ridge=5e-14
r6l_x128w	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=128 ridge=2.5e-14
r6l_xgl	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=gp N=128 set=Lay
r6l_xga	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=gp N=128 set=splitall
r6l_xgt	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=gp N=128 top=1.01
r6l_xgr	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=gp N=128 ratio=2
r6l_x512l	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=512 steps=130 ridge=1e-13
r6l_x512v	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=512 steps=130 ridge=5e-14
r6l_x512w	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=512 steps=130 ridge=2.5e-14
r6l_x512u	python -W ignore dense.py path o.jsonl h=1 fac=lay nq=8 case=bx N=512 steps=130 ridge=1e-11
