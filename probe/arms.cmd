r9flm-1-s25	mkdir -p out && python go.py strand H=.25 dt=.05 && python go.py strand H=.25 dt=.025 && python go.py strand H=.25 dt=.0125
r9flm-1-s12a	mkdir -p out && python go.py strand H=.125 dt=.05 && python go.py strand H=.125 dt=.025
r9flm-1-s12b	mkdir -p out && python go.py strand H=.125 dt=.0125
r9flm-1-sf	mkdir -p out && python go.py strand H=.25 dt=.05 fault=skew && python go.py strand H=.25 dt=.05 deg=5 && python go.py strand H=.25 dt=.05 gt=9 gs=9 gr=12 && python go.py strand H=.25 dt=.05 tau=1e-3
r9flm-1-s3	mkdir -p out && python go.py strand H=.25 gap=.001 dt=.05 && python go.py strand H=.25 gap=.001 dt=.025 && python go.py strand H=.25 gap=.001 dt=.0125
r9flm-1-s3b	mkdir -p out && python go.py strand H=.125 gap=.001 dt=.05 && python go.py strand H=.125 gap=.001 dt=.025
r9flm-1-p5	mkdir -p out && python go.py pair H=.5 dt=.05 && python go.py pair H=.5 dt=.025 && python go.py pair H=.5 dt=.0125
r9flm-1-p25	mkdir -p out && python go.py pair H=.25 dt=.05 && python go.py pair H=.25 dt=.025 && python go.py pair H=.25 dt=.0125
r9flm-1-t25	mkdir -p out && python go.py three H=.25 gap=.01 dt=.05 && python go.py three H=.25 gap=.01 dt=.025 && python go.py three H=.25 gap=.001 dt=.05 && python go.py three H=.25 gap=.001 dt=.025
r9flm-1-t12	mkdir -p out && python go.py three H=.125 gap=.01 dt=.05 && python go.py three H=.125 gap=.01 dt=.025
