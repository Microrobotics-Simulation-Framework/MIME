r6l_t256a	python -W ignore dense.py path o.jsonl case=bx N=256 steps=128 h=1 fac=lay nq=10
r6l_t512a	python -W ignore dense.py path o.jsonl case=bx N=512 steps=200 h=1 fac=lay nq=10
r6l_t256f	python -W ignore dense.py path o.jsonl case=bx N=256 steps=128 h=1 fac=lay nq=10 frame=1
r6l_t512f	python -W ignore dense.py path o.jsonl case=bx N=512 steps=200 h=1 fac=lay nq=10 frame=1
r6l_t256b	python -W ignore dense.py path o.jsonl case=bx N=256 steps=128 h=.5 fac=lay nq=10
r6l_t512b	python -W ignore dense.py path o.jsonl case=bx N=512 steps=200 h=.5 fac=lay nq=10
r6l_t256g	python -W ignore dense.py path o.jsonl case=bx N=256 steps=128 h=.5 fac=lay nq=10 frame=1
r6l_t512g	python -W ignore dense.py path o.jsonl case=bx N=512 steps=200 h=.5 fac=lay nq=10 frame=1
r6l_t128g	python -W ignore dense.py path o.jsonl case=bx N=128 steps=64 h=.5 fac=lay nq=10 frame=1
r6l_tq	python -W ignore bank.py o.jsonl kind=chamber,edge,blade,fins,valve g=.3,.1 h=1 NL=6 forms=cut/set=LayB/nq=12,cut/set=LayB/least=.015625/nq=12
