u-0-0.25	mkdir -p out && python go.py uni out/r.jsonl c=0.25,b=0.1,ang=0,rule=SPIN c=0.25,b=0.007,ang=0,rule=SPIN c=0.25,b=1e-05,ang=0,rule=SPIN
u-0-1	mkdir -p out && python go.py uni out/r.jsonl c=1,b=0.1,ang=0,rule=SPIN c=1,b=0.007,ang=0,rule=SPIN c=1,b=1e-05,ang=0,rule=SPIN
u-0-2	mkdir -p out && python go.py uni out/r.jsonl c=2,b=0.1,ang=0,rule=SPIN c=2,b=0.007,ang=0,rule=SPIN c=2,b=1e-05,ang=0,rule=SPIN
u-0-4	mkdir -p out && python go.py uni out/r.jsonl c=4,b=0.1,ang=0,rule=SPIN c=4,b=0.007,ang=0,rule=SPIN c=4,b=1e-05,ang=0,rule=SPIN
u-0.35-0.25	mkdir -p out && python go.py uni out/r.jsonl c=0.25,b=0.1,ang=0.35,rule=SPIN c=0.25,b=0.007,ang=0.35,rule=SPIN c=0.25,b=1e-05,ang=0.35,rule=SPIN
u-0.35-1	mkdir -p out && python go.py uni out/r.jsonl c=1,b=0.1,ang=0.35,rule=SPIN c=1,b=0.007,ang=0.35,rule=SPIN c=1,b=1e-05,ang=0.35,rule=SPIN
u-0.35-2	mkdir -p out && python go.py uni out/r.jsonl c=2,b=0.1,ang=0.35,rule=SPIN c=2,b=0.007,ang=0.35,rule=SPIN c=2,b=1e-05,ang=0.35,rule=SPIN
u-0.35-4	mkdir -p out && python go.py uni out/r.jsonl c=4,b=0.1,ang=0.35,rule=SPIN c=4,b=0.007,ang=0.35,rule=SPIN c=4,b=1e-05,ang=0.35,rule=SPIN
k-0.5	mkdir -p out && python go.py scen out/r.jsonl kol n=12,co=0.5,b=.007,ns=40,rule=SPIN n=12,co=0.5,b=.0002,ns=40,rule=SPIN
k-2	mkdir -p out && python go.py scen out/r.jsonl kol n=12,co=2,b=.007,ns=40,rule=SPIN n=12,co=2,b=.0002,ns=40,rule=SPIN
k-4	mkdir -p out && python go.py scen out/r.jsonl kol n=12,co=4,b=.007,ns=40,rule=SPIN n=12,co=4,b=.0002,ns=40,rule=SPIN
d-disc-0.15-60	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=disc,V=0.15,turns=1,spt=60,rule=SPIN
d-disc-0.15-120	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=disc,V=0.15,turns=1,spt=120,rule=SPIN
d-disc-0.15-240	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=disc,V=0.15,turns=1,spt=240,rule=SPIN
d-disc-0.75-60	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=disc,V=0.75,turns=1,spt=60,rule=SPIN
d-disc-0.75-120	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=disc,V=0.75,turns=1,spt=120,rule=SPIN
d-disc-0.75-240	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=disc,V=0.75,turns=1,spt=240,rule=SPIN
d-ell-0.15-60	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=ell,V=0.15,turns=1,spt=60,rule=SPIN
d-ell-0.15-120	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=ell,V=0.15,turns=1,spt=120,rule=SPIN
d-ell-0.15-240	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=ell,V=0.15,turns=1,spt=240,rule=SPIN
d-ell-0.75-60	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=ell,V=0.75,turns=1,spt=60,rule=SPIN
d-ell-0.75-120	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=ell,V=0.75,turns=1,spt=120,rule=SPIN
d-ell-0.75-240	mkdir -p out && python go.py old out/r.jsonl mode=drv,shape=ell,V=0.75,turns=1,spt=240,rule=SPIN
r-0.45	mkdir -p out && python go.py scen out/r.jsonl rest nu=0.45,ns=30,rule=SPIN nu=0.45,ns=60,rule=SPIN nu=0.45,ns=120,rule=SPIN nu=0.45,ns=240,rule=SPIN
r-4.5	mkdir -p out && python go.py scen out/r.jsonl rest nu=4.5,ns=30,rule=SPIN nu=4.5,ns=60,rule=SPIN nu=4.5,ns=120,rule=SPIN nu=4.5,ns=240,rule=SPIN
