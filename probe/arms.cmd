dg-fp-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=12,co=.2,share=.1 T=1,ReC=0.1,n=24,co=.4,share=.1 T=1,ReC=0.1,n=24,co=.2,share=.1
d4-fp-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=48,co=.4,share=.1
dg-fp-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=12,co=.2,share=.1 T=1,ReC=1,n=24,co=.4,share=.1 T=1,ReC=1,n=24,co=.2,share=.1
d4-fp-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=48,co=.4,share=.1
dg-fp-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=12,co=.2,share=.1 T=1,ReC=10,n=24,co=.4,share=.1 T=1,ReC=10,n=24,co=.2,share=.1
d4-fp-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=48,co=.4,share=.1
dg-fp-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=12,co=.2,share=.1 T=1,ReC=100,n=24,co=.4,share=.1 T=1,ReC=100,n=24,co=.2,share=.1
d4-fp-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=48,co=.4,share=.1
dg-fp-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=12,co=.2,share=.1 T=1,ReC=1000,n=24,co=.4,share=.1 T=1,ReC=1000,n=24,co=.2,share=.1
d4-fp-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=48,co=.4,share=.1
thick-fp	mkdir -p out && python scen.py out/s.jsonl rest nu=0.045,ns=30,share=.1 nu=0.045,ns=60,share=.1 nu=0.045,ns=120,share=.1 nu=0.45,ns=30,share=.1 nu=0.45,ns=60,share=.1 nu=0.45,ns=120,share=.1 nu=4.5,ns=30,share=.1 nu=4.5,ns=60,share=.1 nu=4.5,ns=120,share=.1
dg-tod-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=12,co=.2,rule=today T=1,ReC=0.1,n=24,co=.4,rule=today T=1,ReC=0.1,n=24,co=.2,rule=today
d4-tod-0.1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=0.1,n=48,co=.4,rule=today
dg-tod-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=12,co=.2,rule=today T=1,ReC=1,n=24,co=.4,rule=today T=1,ReC=1,n=24,co=.2,rule=today
d4-tod-1	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1,n=48,co=.4,rule=today
dg-tod-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=12,co=.2,rule=today T=1,ReC=10,n=24,co=.4,rule=today T=1,ReC=10,n=24,co=.2,rule=today
d4-tod-10	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=10,n=48,co=.4,rule=today
dg-tod-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=12,co=.2,rule=today T=1,ReC=100,n=24,co=.4,rule=today T=1,ReC=100,n=24,co=.2,rule=today
d4-tod-100	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=100,n=48,co=.4,rule=today
dg-tod-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=12,co=.2,rule=today T=1,ReC=1000,n=24,co=.4,rule=today T=1,ReC=1000,n=24,co=.2,rule=today
d4-tod-1000	mkdir -p out && python scen.py out/s.jsonl drag T=1,ReC=1000,n=48,co=.4,rule=today
thick-tod	mkdir -p out && python scen.py out/s.jsonl rest nu=0.045,ns=30,rule=today nu=0.045,ns=60,rule=today nu=0.045,ns=120,rule=today nu=0.45,ns=30,rule=today nu=0.45,ns=60,rule=today nu=0.45,ns=120,rule=today nu=4.5,ns=30,rule=today nu=4.5,ns=60,rule=today nu=4.5,ns=120,rule=today
wl	mkdir -p out && python scen.py out/s.jsonl wall g=1 g=0.5 g=0.3 g=0.1 g=0.05 g=.1,close=cap g=.1,close=at
tw	mkdir -p out && python scen.py out/s.jsonl two g=1 g=0.3 g=0.05
d-disc	mkdir -p out && python run.py out/r.jsonl mode=drv,shape=disc,V=0.15,turns=1 mode=drv,shape=disc,V=0.15,turns=1,close=cap mode=drv,shape=disc,V=0.15,turns=1,close=at mode=drv,shape=disc,V=0.3,turns=1 mode=drv,shape=disc,V=0.3,turns=1,close=cap mode=drv,shape=disc,V=0.3,turns=1,close=at mode=drv,shape=disc,V=0.75,turns=1 mode=drv,shape=disc,V=0.75,turns=1,close=cap mode=drv,shape=disc,V=0.75,turns=1,close=at
o-disc	mkdir -p out && python run.py out/r.jsonl mode=drv,shape=disc,V=.3,turns=.5,spt=60 mode=drv,shape=disc,V=.3,turns=.5,spt=120 mode=drv,shape=disc,V=.3,turns=.5,spt=240 mode=drv,shape=disc,V=.3,turns=.5,spt=480
n-disc	mkdir -p out && python run.py out/r.jsonl mode=held,shape=disc,turns=1,nu=0 mode=held,shape=disc,turns=1,nu=0,close=cap mode=held,shape=disc,turns=1,nu=1e-6 mode=held,shape=disc,turns=1,nu=1e-6,close=cap mode=held,shape=disc,turns=1,nu=1e-5 mode=held,shape=disc,turns=1,nu=1e-5,close=cap mode=drv,V=.15,shape=disc,turns=1,nu=0 mode=drv,V=.15,shape=disc,turns=1,nu=0,close=cap mode=drv,V=.15,shape=disc,turns=1,nu=1e-6 mode=drv,V=.15,shape=disc,turns=1,nu=1e-6,close=cap mode=drv,V=.15,shape=disc,turns=1,nu=1e-5 mode=drv,V=.15,shape=disc,turns=1,nu=1e-5,close=cap
d-ell	mkdir -p out && python run.py out/r.jsonl mode=drv,shape=ell,V=0.15,turns=1 mode=drv,shape=ell,V=0.15,turns=1,close=cap mode=drv,shape=ell,V=0.15,turns=1,close=at mode=drv,shape=ell,V=0.3,turns=1 mode=drv,shape=ell,V=0.3,turns=1,close=cap mode=drv,shape=ell,V=0.3,turns=1,close=at mode=drv,shape=ell,V=0.75,turns=1 mode=drv,shape=ell,V=0.75,turns=1,close=cap mode=drv,shape=ell,V=0.75,turns=1,close=at
o-ell	mkdir -p out && python run.py out/r.jsonl mode=drv,shape=ell,V=.3,turns=.5,spt=60 mode=drv,shape=ell,V=.3,turns=.5,spt=120 mode=drv,shape=ell,V=.3,turns=.5,spt=240 mode=drv,shape=ell,V=.3,turns=.5,spt=480
n-ell	mkdir -p out && python run.py out/r.jsonl mode=held,shape=ell,turns=1,nu=0 mode=held,shape=ell,turns=1,nu=0,close=cap mode=held,shape=ell,turns=1,nu=1e-6 mode=held,shape=ell,turns=1,nu=1e-6,close=cap mode=held,shape=ell,turns=1,nu=1e-5 mode=held,shape=ell,turns=1,nu=1e-5,close=cap mode=drv,V=.15,shape=ell,turns=1,nu=0 mode=drv,V=.15,shape=ell,turns=1,nu=0,close=cap mode=drv,V=.15,shape=ell,turns=1,nu=1e-6 mode=drv,V=.15,shape=ell,turns=1,nu=1e-6,close=cap mode=drv,V=.15,shape=ell,turns=1,nu=1e-5 mode=drv,V=.15,shape=ell,turns=1,nu=1e-5,close=cap
n48	mkdir -p out && python run.py out/r.jsonl mode=held,shape=ell,turns=.5,n=48,nu=0 mode=held,shape=ell,turns=.5,n=48,nu=1e-5
