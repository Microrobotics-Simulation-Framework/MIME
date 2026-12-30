r9scb-6-r1	mkdir -p out && python relx.py ref out/ref_.00625_1.json dt=.00625 T=1 f=1 ; python relx.py ref out/ref_.0125_1.json dt=.0125 T=1 f=1
r9scb-6-s1	mkdir -p out && MIX=6 DROP=1e-11 python -W ignore relx.py str out/str_mid_.05.json store=mid dt=.05 T=1 ; MIX=6 DROP=1e-11 python -W ignore relx.py str out/str_grid_.05.json store=grid dt=.05 T=1
r9scb-6-c1	mkdir -p out && MIX=6 LATF=form1c python -W ignore relx.py lat out/1c_mid_.05.json store=mid dt=.05 T=.8 fine=1
