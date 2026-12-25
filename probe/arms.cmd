h-disc-s01	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,share=.1
h-disc-s0	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,share=0
h-disc-s03	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,share=.3
h-disc-s1	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,share=1
h-disc-tod	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,rule=today
h-disc-at	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,close=at
h-disc-cap	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=disc,close=cap
g-disc-mid	mkdir -p out && python run.py out/r.jsonl mode=G,shape=disc,V=0.45 mode=G,shape=disc,V=0.6 mode=G,shape=disc,V=.6,close=cap
gt-disc	mkdir -p out && python run.py out/r.jsonl mode=G,turns=1,shape=disc,V=.75,spt=120 mode=G,turns=1,shape=disc,V=.75,spt=180 mode=G,turns=1,shape=disc,V=.75,spt=240
g48-disc-0	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=disc,V=0
g48-disc-0.15	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=disc,V=0.15
g48-disc-0.3	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=disc,V=0.3
g48-disc-0.45	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=disc,V=0.45
dq-disc	mkdir -p out && python run.py out/r.jsonl mode=drv,turns=.25,shape=disc,V=.75,spt=60 mode=drv,turns=.25,shape=disc,V=.75,spt=120 mode=drv,turns=.25,shape=disc,V=.75,spt=240 mode=drv,turns=.25,shape=disc,V=.75,spt=480 mode=drv,turns=.25,rule=today,shape=disc,V=.75,spt=60 mode=drv,turns=.25,rule=today,shape=disc,V=.75,spt=120 mode=drv,turns=.25,rule=today,shape=disc,V=.75,spt=240 mode=drv,turns=.25,rule=today,shape=disc,V=.75,spt=480 mode=drv,turns=.25,shape=disc,V=.75,close=cap
dr-disc	mkdir -p out && python run.py out/r.jsonl mode=drv,turns=.4,shape=disc,V=.45,spt=60 mode=drv,turns=.4,shape=disc,V=.45,spt=120 mode=drv,turns=.4,shape=disc,V=.45,spt=240 mode=drv,turns=.4,shape=disc,V=.45,spt=480
h-ell-s01	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,share=.1
h-ell-s0	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,share=0
h-ell-s03	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,share=.3
h-ell-s1	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,share=1
h-ell-tod	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,rule=today
h-ell-at	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,close=at
h-ell-cap	mkdir -p out && python run.py out/r.jsonl mode=held,turns=10,shape=ell,close=cap
g-ell-mid	mkdir -p out && python run.py out/r.jsonl mode=G,shape=ell,V=0.45 mode=G,shape=ell,V=0.6 mode=G,shape=ell,V=.6,close=cap
gt-ell	mkdir -p out && python run.py out/r.jsonl mode=G,turns=1,shape=ell,V=.75,spt=120 mode=G,turns=1,shape=ell,V=.75,spt=180 mode=G,turns=1,shape=ell,V=.75,spt=240
g48-ell-0	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=ell,V=0
g48-ell-0.15	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=ell,V=0.15
g48-ell-0.3	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=ell,V=0.3
g48-ell-0.45	mkdir -p out && python run.py out/r.jsonl mode=G,n=48,turns=.75,shape=ell,V=0.45
dq-ell	mkdir -p out && python run.py out/r.jsonl mode=drv,turns=.25,shape=ell,V=.75,spt=60 mode=drv,turns=.25,shape=ell,V=.75,spt=120 mode=drv,turns=.25,shape=ell,V=.75,spt=240 mode=drv,turns=.25,shape=ell,V=.75,spt=480 mode=drv,turns=.25,rule=today,shape=ell,V=.75,spt=60 mode=drv,turns=.25,rule=today,shape=ell,V=.75,spt=120 mode=drv,turns=.25,rule=today,shape=ell,V=.75,spt=240 mode=drv,turns=.25,rule=today,shape=ell,V=.75,spt=480 mode=drv,turns=.25,shape=ell,V=.75,close=cap
dr-ell	mkdir -p out && python run.py out/r.jsonl mode=drv,turns=.4,shape=ell,V=.45,spt=60 mode=drv,turns=.4,shape=ell,V=.45,spt=120 mode=drv,turns=.4,shape=ell,V=.45,spt=240 mode=drv,turns=.4,shape=ell,V=.45,spt=480
small	mkdir -p out && python run.py out/r.jsonl mode=held,shape=ell,turns=1,spt=60 mode=held,shape=ell,turns=1,spt=240
small9	mkdir -p out && python run.py out/r.jsonl mode=held,shape=ell,turns=1,spt=960
small9m	mkdir -p out && python run.py out/r.jsonl mode=held,shape=ell,turns=1,spt=960,n=12,m=1 mode=held,shape=ell,turns=1,spt=960,n=12,m=4 mode=held,shape=ell,turns=1,spt=60,n=12,m=1 mode=held,shape=ell,turns=1,spt=60,n=12,m=4
m	mkdir -p out && python run.py out/r.jsonl mode=G,V=.75,m=1 mode=held,m=1 mode=held,m=4
tg-share01	mkdir -p out && python scen.py out/s.jsonl tg V=0,ns=10,T=1,share=.1 V=0,ns=20,T=1,share=.1 V=0,ns=40,T=1,share=.1 V=0,ns=80,T=1,share=.1 V=0,ns=160,T=1,share=.1 V=0.5,ns=10,T=1,share=.1 V=0.5,ns=20,T=1,share=.1 V=0.5,ns=40,T=1,share=.1 V=0.5,ns=80,T=1,share=.1 V=0.5,ns=160,T=1,share=.1 V=.5,n=12,ns=40,T=1,share=.1 V=.5,n=12,ns=80,T=1,share=.1
tn-share01	mkdir -p out && python scen.py out/s.jsonl tg V=0,nu=2e-2,ns=5,T=1,share=.1 V=0,nu=2e-2,ns=10,T=1,share=.1 V=0,nu=2e-2,ns=20,T=1,share=.1 V=0,nu=2e-2,ns=40,T=1,share=.1 V=.5,n=48,ns=40,T=1,share=.1
st-share01	mkdir -p out && python scen.py out/s.jsonl stop spt=30,share=.1 spt=60,share=.1 spt=120,share=.1 spt=240,share=.1
re-share01	mkdir -p out && python scen.py out/s.jsonl rest ns=15,share=.1 ns=30,share=.1 ns=60,share=.1 ns=120,share=.1 ns=240,share=.1
tg-share0	mkdir -p out && python scen.py out/s.jsonl tg V=0,ns=10,T=1,share=0 V=0,ns=20,T=1,share=0 V=0,ns=40,T=1,share=0 V=0,ns=80,T=1,share=0 V=0,ns=160,T=1,share=0 V=0.5,ns=10,T=1,share=0 V=0.5,ns=20,T=1,share=0 V=0.5,ns=40,T=1,share=0 V=0.5,ns=80,T=1,share=0 V=0.5,ns=160,T=1,share=0 V=.5,n=12,ns=40,T=1,share=0 V=.5,n=12,ns=80,T=1,share=0
tn-share0	mkdir -p out && python scen.py out/s.jsonl tg V=0,nu=2e-2,ns=5,T=1,share=0 V=0,nu=2e-2,ns=10,T=1,share=0 V=0,nu=2e-2,ns=20,T=1,share=0 V=0,nu=2e-2,ns=40,T=1,share=0 V=.5,n=48,ns=40,T=1,share=0
st-share0	mkdir -p out && python scen.py out/s.jsonl stop spt=30,share=0 spt=60,share=0 spt=120,share=0 spt=240,share=0
re-share0	mkdir -p out && python scen.py out/s.jsonl rest ns=15,share=0 ns=30,share=0 ns=60,share=0 ns=120,share=0 ns=240,share=0
tg-share1	mkdir -p out && python scen.py out/s.jsonl tg V=0,ns=10,T=1,share=1 V=0,ns=20,T=1,share=1 V=0,ns=40,T=1,share=1 V=0,ns=80,T=1,share=1 V=0,ns=160,T=1,share=1 V=0.5,ns=10,T=1,share=1 V=0.5,ns=20,T=1,share=1 V=0.5,ns=40,T=1,share=1 V=0.5,ns=80,T=1,share=1 V=0.5,ns=160,T=1,share=1 V=.5,n=12,ns=40,T=1,share=1 V=.5,n=12,ns=80,T=1,share=1
tn-share1	mkdir -p out && python scen.py out/s.jsonl tg V=0,nu=2e-2,ns=5,T=1,share=1 V=0,nu=2e-2,ns=10,T=1,share=1 V=0,nu=2e-2,ns=20,T=1,share=1 V=0,nu=2e-2,ns=40,T=1,share=1 V=.5,n=48,ns=40,T=1,share=1
st-share1	mkdir -p out && python scen.py out/s.jsonl stop spt=30,share=1 spt=60,share=1 spt=120,share=1 spt=240,share=1
re-share1	mkdir -p out && python scen.py out/s.jsonl rest ns=15,share=1 ns=30,share=1 ns=60,share=1 ns=120,share=1 ns=240,share=1
tg-ruletoday	mkdir -p out && python scen.py out/s.jsonl tg V=0,ns=10,T=1,rule=today V=0,ns=20,T=1,rule=today V=0,ns=40,T=1,rule=today V=0,ns=80,T=1,rule=today V=0,ns=160,T=1,rule=today V=0.5,ns=10,T=1,rule=today V=0.5,ns=20,T=1,rule=today V=0.5,ns=40,T=1,rule=today V=0.5,ns=80,T=1,rule=today V=0.5,ns=160,T=1,rule=today V=.5,n=12,ns=40,T=1,rule=today V=.5,n=12,ns=80,T=1,rule=today
tn-ruletoday	mkdir -p out && python scen.py out/s.jsonl tg V=0,nu=2e-2,ns=5,T=1,rule=today V=0,nu=2e-2,ns=10,T=1,rule=today V=0,nu=2e-2,ns=20,T=1,rule=today V=0,nu=2e-2,ns=40,T=1,rule=today V=.5,n=48,ns=40,T=1,rule=today
st-ruletoday	mkdir -p out && python scen.py out/s.jsonl stop spt=30,rule=today spt=60,rule=today spt=120,rule=today spt=240,rule=today
re-ruletoday	mkdir -p out && python scen.py out/s.jsonl rest ns=15,rule=today ns=30,rule=today ns=60,rule=today ns=120,rule=today ns=240,rule=today
dg-share01-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=12,co=.2,share=.1 T=1,ReC=0.1,n=24,share=.1 T=1,ReC=0.1,n=24,co=.2,share=.1
d4-share01-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=48,co=.4,share=.1
dg-share01-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=12,co=.2,share=.1 T=1,ReC=1,n=24,share=.1 T=1,ReC=1,n=24,co=.2,share=.1
d4-share01-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=48,co=.4,share=.1
dg-share01-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=12,co=.2,share=.1 T=1,ReC=10,n=24,share=.1 T=1,ReC=10,n=24,co=.2,share=.1
d4-share01-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=48,co=.4,share=.1
dg-share01-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=12,co=.2,share=.1 T=1,ReC=100,n=24,share=.1 T=1,ReC=100,n=24,co=.2,share=.1
d4-share01-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=48,co=.4,share=.1
dg-share01-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=12,co=.2,share=.1 T=1,ReC=1000,n=24,share=.1 T=1,ReC=1000,n=24,co=.2,share=.1
d4-share01-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=48,co=.4,share=.1
wl-share01	mkdir -p out && python scen.py out/s.jsonl wall g=1,share=.1 g=0.5,share=.1 g=0.3,share=.1 g=0.1,share=.1 g=0.05,share=.1 g=.1,close=cap
tw-share01	mkdir -p out && python scen.py out/s.jsonl two g=1,share=.1 g=0.3,share=.1 g=0.05,share=.1
dg-ruletoday-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=12,co=.2,rule=today T=1,ReC=0.1,n=24,rule=today T=1,ReC=0.1,n=24,co=.2,rule=today
d4-ruletoday-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=48,co=.4,rule=today
dg-ruletoday-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=12,co=.2,rule=today T=1,ReC=1,n=24,rule=today T=1,ReC=1,n=24,co=.2,rule=today
d4-ruletoday-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=48,co=.4,rule=today
dg-ruletoday-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=12,co=.2,rule=today T=1,ReC=10,n=24,rule=today T=1,ReC=10,n=24,co=.2,rule=today
d4-ruletoday-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=48,co=.4,rule=today
dg-ruletoday-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=12,co=.2,rule=today T=1,ReC=100,n=24,rule=today T=1,ReC=100,n=24,co=.2,rule=today
d4-ruletoday-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=48,co=.4,rule=today
dg-ruletoday-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=12,co=.2,rule=today T=1,ReC=1000,n=24,rule=today T=1,ReC=1000,n=24,co=.2,rule=today
d4-ruletoday-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=48,co=.4,rule=today
wl-ruletoday	mkdir -p out && python scen.py out/s.jsonl wall g=1,rule=today g=0.5,rule=today g=0.3,rule=today g=0.1,rule=today g=0.05,rule=today
tw-ruletoday	mkdir -p out && python scen.py out/s.jsonl two g=1,rule=today g=0.3,rule=today g=0.05,rule=today
ang	mkdir -p out && python scen.py out/s.jsonl ang n=24,ns=10,V=0,A=.1,B=.1 n=24,ns=10,V=0,A=.1,B=.06 n=24,ns=10,V=0,A=.1,B=.06,nu=4.5e-3 n=48,ns=10,V=0,A=.1,B=.1
