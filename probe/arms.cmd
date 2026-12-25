s_30	python fcase.py s_30 case=spin h=0.05 H=0.025 dt=0.209439510239 T=62.831853,case=spin h=0.05 H=0.025 dt=0.209439510239 T=62.831853 two=0 rg=0
s_60	python fcase.py s_60 case=spin h=0.05 H=0.025 dt=0.104719755120 T=62.831853
s_60C	python fcase.py s_60C case=spin h=0.05 H=0.025 dt=0.104719755120 T=62.831853 two=0 rg=0
s_60s	python fcase.py s_60s case=spin h=0.05 H=0.025 dt=0.104719755120 T=62.831853 soft=1e-3
s_60sC	python fcase.py s_60sC case=spin h=0.05 H=0.025 dt=0.104719755120 T=62.831853 soft=1e-3 two=0 rg=0
s_120	python fcase.py s_120 case=spin h=0.05 H=0.025 dt=0.052359877560 T=62.831853
s_60h	python fcase.py s_60h case=spin h=0.025 H=0.0125 dt=0.104719755120 T=31.415927
s_r	python bref.py s_r a=.2 b=.12 pin=0 x0=.5 y0=.5 turns=10 spt=60,a=.2 b=.12 pin=0 x0=.5 y0=.5 turns=10 spt=120
