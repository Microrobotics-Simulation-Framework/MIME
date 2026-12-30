r9scb-7-r2	mkdir -p out && python relx.py ref out/ref_.00625_.7.json dt=.00625 T=1 f=.7 ; python relx.py ref out/ref_.003125_1.json dt=.003125 T=1 f=1
r9scb-7-s2	mkdir -p out && MIX=6 DROP=1e-11 python -W ignore relx.py str out/str_mid_.025.json store=mid dt=.025 T=1
r9scb-7-c2	mkdir -p out && LATF=form1c python -W ignore relx.py lat out/1c_grid_.05.json store=grid dt=.05 T=.8
