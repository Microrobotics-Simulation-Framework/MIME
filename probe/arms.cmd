r0	LEAN=leanu python -W ignore bank.py o.jsonl box0,box2 .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl box0,box2 .3,.1,.01,.001 .5 lat=0-3
r1	LEAN=leanu python -W ignore bank.py o.jsonl box5,box10 .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl box5,box10 .3,.1,.01,.001 .5 lat=0-3
r2	LEAN=leanu python -W ignore bank.py o.jsonl box45,edge .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl box45,edge .3,.1,.01,.001 .5 lat=0-3
r3	LEAN=leanu python -W ignore bank.py o.jsonl blade,chamber .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl blade,chamber .3,.1,.01,.001 .5 lat=0-3
r4	LEAN=leanu python -W ignore bank.py o.jsonl plug,nook .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl plug,nook .3,.1,.01,.001 .5 lat=0-3
r5	LEAN=leanu python -W ignore bank.py o.jsonl gate,pair .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl gate,pair .3,.1,.01,.001 .5 lat=0-3
r6	LEAN=leanu python -W ignore bank.py o.jsonl slot,comb .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl slot,comb .3,.1,.01,.001 .5 lat=0-3
r7	LEAN=leanu python -W ignore bank.py o.jsonl cee,fins .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl cee,fins .3,.1,.01,.001 .5 lat=0-3
r8	LEAN=leanu python -W ignore bank.py o.jsonl valve,plates .3,.1,.01,.001 1 && LEAN=leanu python -W ignore bank.py o.jsonl valve,plates .3,.1,.01,.001 .5 lat=0-3
d100true0	LEAN=leanu python -W ignore step.py o.jsonl true 100 0,1,2
d100true3	LEAN=leanu python -W ignore step.py o.jsonl true 100 3,4,5
d100true6	LEAN=leanu python -W ignore step.py o.jsonl true 100 6,7,8
d100true9	LEAN=leanu python -W ignore step.py o.jsonl true 100 9,10,11
d3e3true0	LEAN=leanu python -W ignore step.py o.jsonl true 3e3 0,1,2
d3e3true3	LEAN=leanu python -W ignore step.py o.jsonl true 3e3 3,4,5
d3e3true6	LEAN=leanu python -W ignore step.py o.jsonl true 3e3 6,7,8
d3e3true9	LEAN=leanu python -W ignore step.py o.jsonl true 3e3 9,10,11
d1e4true0	LEAN=leanu python -W ignore step.py o.jsonl true 1e4 0,1,2
d1e4true3	LEAN=leanu python -W ignore step.py o.jsonl true 1e4 3,4,5
d1e4true6	LEAN=leanu python -W ignore step.py o.jsonl true 1e4 6,7,8
d1e4true9	LEAN=leanu python -W ignore step.py o.jsonl true 1e4 9,10,11
pbx64h1	LEAN=leanu python -W ignore mar.py o.jsonl L bx 64 1
pbt64h1	LEAN=leanu python -W ignore mar.py o.jsonl L bt 64 1
pgp64h1	LEAN=leanu python -W ignore mar.py o.jsonl L gp 64 1
ppl64h1	LEAN=leanu python -W ignore mar.py o.jsonl L pl 64 1
