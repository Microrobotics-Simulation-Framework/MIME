r6l_v0	python -W ignore bank.py o.jsonl kind=box0,box2 g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v1	python -W ignore bank.py o.jsonl kind=box5,box10 g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v2	python -W ignore bank.py o.jsonl kind=box45,edge g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v3	python -W ignore bank.py o.jsonl kind=blade,chamber g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v4	python -W ignore bank.py o.jsonl kind=plug,nook g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v5	python -W ignore bank.py o.jsonl kind=plates,pair g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v6	python -W ignore bank.py o.jsonl kind=gate g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_v7	python -W ignore bank.py o.jsonl kind=valve g=.3,.1,.01,.001 h=1 NL=3 forms=cut/set=split/nq=10
r6l_vr	python -W ignore bank.py o.jsonl kind=chamber g=.3,.1,.01,.001 h=1 NL=2 forms=cut/set=splitR/nq=10
r6l_vlevel	python -W ignore dense.py acc o.jsonl key=level:.75,level:1,level:1.3,level:2 a=0,100,1e4 h=1 fac=lay lat=3 set=split nq=10
r6l_vturn	python -W ignore dense.py acc o.jsonl key=turn:.75,turn:1,turn:1.3,turn:2 a=0,100,1e4 h=1 fac=lay lat=3 set=split nq=10
r6l_vplate	python -W ignore dense.py acc o.jsonl key=plate:.75,plate:1,plate:1.3,plate:2 a=0,100,1e4 h=1 fac=lay lat=3 set=split nq=10
r6l_vcorner3	python -W ignore dense.py acc o.jsonl key=corner3:.75,corner3:1,corner3:1.3,corner3:2 a=0,100,1e4 h=1 fac=lay lat=3 set=split nq=10
r6l_vnest	python -W ignore dense.py acc o.jsonl key=nest:.75,nest:1,nest:1.3,nest:2 a=0,100,1e4 h=1 fac=lay lat=3 set=split nq=10
r6l_vbt64	python -W ignore dense.py path o.jsonl case=bt N=64 h=1 fac=lay set=split
r6l_vbt128	python -W ignore dense.py path o.jsonl case=bt N=128 h=1 fac=lay set=split
r6l_vgp64	python -W ignore dense.py path o.jsonl case=gp N=64 h=1 fac=lay set=split
r6l_vgp128	python -W ignore dense.py path o.jsonl case=gp N=128 h=1 fac=lay set=split
r6l_vbx32	python -W ignore dense.py path o.jsonl case=bx N=32 h=1 fac=lay set=split
r6l_vbx512	python -W ignore dense.py path o.jsonl case=bx N=512 steps=130 h=1 fac=lay set=split
