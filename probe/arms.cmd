e1	python -W ignore vso.py softer sof_f_h015_05.json plain=1 say=0 aug=16 cell=.3333333333 h0=.015 ; python -W ignore vso.py softer sof_f_h015_025.json plain=1 say=0 aug=16 cell=.3333333333 h0=.015 dt=.025
e2	python -W ignore vso.py softer sof_f_h03_025.json plain=1 say=0 aug=16 cell=.3333333333 dt=.025 ; python -W ignore vso.py softer sof_f_h08_05.json plain=1 say=0 aug=16 cell=.3333333333 h0=.08 ; python -W ignore vso.py softer sof_f_h0075_05.json plain=1 say=0 aug=16 cell=.3333333333 h0=.0075
e3	python -W ignore vso.py softer sof_f64_h03_05.json plain=1 say=0 aug=64 cell=.3333333333 ; python -W ignore vso.py softer sof_f64_h015_05.json plain=1 say=0 aug=64 cell=.3333333333 h0=.015
e4	python -W ignore vso.py release rel_f_05.json plain=1 say=0 aug=16 ; python -W ignore vso.py release rel_f_h015_05.json plain=1 say=0 aug=16 h0=.015 ; python -W ignore vso.py release rel_f_h015_025.json plain=1 say=0 aug=16 h0=.015 dt=.025
e5	python -W ignore vso.py release rel_f_0125.json plain=1 say=0 aug=16 dt=.0125
e6	python -W ignore vso.py dense den_f_025.json plain=1 say=0 aug=16 dt=.025 ; python -W ignore vso.py dense den_f_0125.json plain=1 say=0 aug=16 dt=.0125
e7	python -W ignore vso.py hard har_f_h03_05.json plain=1 say=0 aug=16 ; python -W ignore vso.py hard har_f_h015_025.json plain=1 say=0 aug=16 h0=.015 dt=.025 ; python -W ignore vso.py hard har_f_h0075_05.json plain=1 say=0 aug=16 h0=.0075
e8	python -W ignore vso.py stiff sti_f_05.json plain=1 say=0 aug=16 ; python -W ignore vso.py stiff sti_f_025.json plain=1 say=0 aug=16 dt=.025
