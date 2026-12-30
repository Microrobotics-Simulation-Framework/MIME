b1	python -W ignore vso.py release rel_05.json plain=1 ; python -W ignore vso.py release rel_025.json plain=1 dt=.025
b2	python -W ignore vso.py dense den_05.json plain=1 ; python -W ignore vso.py dense den_025.json plain=1 dt=.025 ; python -W ignore vso.py dense den_h015_025.json plain=1 dt=.025 h0=.015
b3	python -W ignore vso.py hard har_h015_025.json plain=1 h0=.015 dt=.025
b4	python -W ignore vso.py hard har_h015_0125.json plain=1 h0=.015 dt=.0125 T=.8
b5	python -W ignore vso.py hard har_h03_025.json plain=1 dt=.025 ; python -W ignore vso.py hard har_h1_05.json plain=1 h0=.08 ; python -W ignore vso.py hard har_h1_025.json plain=1 h0=.08 dt=.025
b6	python -W ignore vso.py softer sof_h03_025.json dt=.025 ; python -W ignore vso.py softer sof_h1_05.json h0=.08 ; python -W ignore vso.py softer sof_h1_025.json h0=.08 dt=.025
b7	python -W ignore vso.py softer sof_h015_05.json h0=.015 ; python -W ignore vso.py softer sof_h015_025.json h0=.015 dt=.025
b8	python -W ignore vso.py hard har_d_h015_05.json h0=.015 ; python -W ignore vso.py hard har_d_h015_025.json h0=.015 dt=.025
b9	python -W ignore vso.py stiff sti_05.json plain=1 ; python -W ignore vso.py stiff sti_025.json plain=1 dt=.025 ; python -W ignore vso.py stiff sti_share_05.json plain=1 fault=share
b10	python -W ignore vso.py release rel_onep_05.json plain=1 fault=onep T=1 ; python -W ignore vso.py release rel_guess_05.json plain=1 fault=guess T=1 ; python -W ignore vso.py dense den_G_05.json plain=1 Gx=1.1 ; python -W ignore vso.py dense den_onep_05.json plain=1 fault=onep
b11	python -W ignore vso.py pair h0=.08 ; python -W ignore vso.py pair h0=.03 ; python -W ignore vso.py pair h0=.015 ; python -W ignore vso.py pair cell=.25 ; python -W ignore vso.py pair cell=.2 h0=.015 ; python -W ignore vso.py pair fault=onep ; python -W ignore vso.py pair th=0 ; python -W ignore vso.py pair th=1e-6
b12	python -W ignore vso.py release rel_h015_05.json plain=1 h0=.015 ; python -W ignore vso.py release rel_h08_05.json plain=1 h0=.08
