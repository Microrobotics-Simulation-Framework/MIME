steep-5	python -W ignore run.py steep .5
bent-5	python -W ignore run.py bent .5
cbent-5-none	python -W ignore run.py bent .5 m=1 core=none
cbent-5-5	python -W ignore run.py bent .5 m=1 core=.5
cbent-5-r	python -W ignore run.py bent .5 m=1 core=r
rigbox-1	python -W ignore run.py rigbox 1
rigbox-5-0	python -W ignore run.py rigbox .5 m=0
rigbox-5-1	python -W ignore run.py rigbox .5 m=1
rigbox-5-2	python -W ignore run.py rigbox .5 m=2
sfilm-1-0	python -W ignore run.py sfilm 1 m=0
sfilm-1-1	python -W ignore run.py sfilm 1 m=1
sfilm-1-2	python -W ignore run.py sfilm 1 m=2
sfilm-5-0	python -W ignore run.py sfilm .5 m=0
sfilm-5-1	python -W ignore run.py sfilm .5 m=1
sfilm-5-2	python -W ignore run.py sfilm .5 m=2
dsteep-5-100	python -W ignore run.py steep .5 m=1 a=100
dsteep-5-100tied	python -W ignore run.py steep .5 m=1 a=100 tied
dsteep-5-1e4	python -W ignore run.py steep .5 m=1 a=1e4
dsteep-5-1e4tied	python -W ignore run.py steep .5 m=1 a=1e4 tied
thin-25	python -W ignore run.py thin .25 m=0
turned-25	python -W ignore run.py turned .25 m=0
unlikeB-25	python -W ignore run.py unlikeB .25 m=0
unlikeA-25	python -W ignore run.py unlikeA .25 m=2
rigdisc-25	python -W ignore run.py rigdisc .25 m=2
rigdisc-kn-1	python -W ignore run.py rigdisc 1 m=2 nq=12
rigdisc-kn-5	python -W ignore run.py rigdisc .5 m=2 nq=12
