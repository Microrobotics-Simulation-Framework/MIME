r6l_wA64	PAIR=A python -W ignore dense.py path o.jsonl case=bx N=64 h=1 fac=lay set=split
r6l_wA128	PAIR=A python -W ignore dense.py path o.jsonl case=bx N=128 h=1 fac=lay set=split
r6l_wAg	PAIR=A python -W ignore dense.py path o.jsonl case=gp N=64 h=1 fac=lay set=split
r6l_wAd	PAIR=A python -W ignore dense.py acc o.jsonl key=plate:.75,plate:1,plate:2,level:1,nest:1 a=0,100,1e4 h=1 fac=lay lat=3 set=split
r6l_wAr	PAIR=A python -W ignore bank.py o.jsonl kind=blade,edge,box0,box45,plates g=.3,.1,.01 h=1 NL=3 forms=cut/set=split/nq=10
r6l_wB64	PAIR=B python -W ignore dense.py path o.jsonl case=bx N=64 h=1 fac=lay set=split
r6l_wB128	PAIR=B python -W ignore dense.py path o.jsonl case=bx N=128 h=1 fac=lay set=split
r6l_wBg	PAIR=B python -W ignore dense.py path o.jsonl case=gp N=64 h=1 fac=lay set=split
r6l_wBd	PAIR=B python -W ignore dense.py acc o.jsonl key=plate:.75,plate:1,plate:2,level:1,nest:1 a=0,100,1e4 h=1 fac=lay lat=3 set=split
r6l_wBr	PAIR=B python -W ignore bank.py o.jsonl kind=blade,edge,box0,box45,plates g=.3,.1,.01 h=1 NL=3 forms=cut/set=split/nq=10
