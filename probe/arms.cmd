r9flm-3-s25	mkdir -p out && python go.py strand H=.25 dt=.05 && python go.py strand H=.25 dt=.025 && python go.py strand H=.25 dt=.0125
r9flm-3-s12	mkdir -p out && python go.py strand H=.125 dt=.05 && python go.py strand H=.125 dt=.025
r9flm-3-s3	mkdir -p out && python go.py strand H=.25 gap=.001 dt=.05 && python go.py strand H=.25 gap=.001 dt=.025 && python go.py strand H=.25 gap=.001 dt=.0125 && python go.py strand H=.25 gap=.001 dt=.00625
r9flm-3-s3b	mkdir -p out && python go.py strand H=.125 gap=.001 dt=.05 && python go.py strand H=.125 gap=.001 dt=.0125
r9flm-3-st	mkdir -p out && python go.py strand H=.25 step=trace && python go.py strand H=.25 dt=.025 step=trace && python go.py strand H=.25 step=trace fault=gain && python go.py strand H=.25 slope=1 deg=5 gap=.001 && python go.py strand H=.25 rho=640 && python go.py strand H=.25 rho=640 dt=.025
r9flm-3-p5	mkdir -p out && python go.py pair H=.5 dt=.0125 && python go.py pair H=.5 dt=.05 gt=10 gs=10 gr=12 && python go.py pair H=.5 dt=.05 rho=1000 h0=.007 && python go.py pair H=.5 dt=.025 rho=1000 h0=.007
r9flm-3-p25	mkdir -p out && python go.py pair H=.25 dt=.025 && python go.py pair H=.25 dt=.0125
r9flm-3-t25	mkdir -p out && python go.py three H=.25 gap=.01 dt=.05 && python go.py three H=.25 gap=.01 dt=.025 && python go.py three H=.25 gap=.01 dt=.0125
r9flm-3-t1	mkdir -p out && python go.py three H=.25 gap=.001 dt=.05 && python go.py three H=.25 gap=.001 dt=.025 && python go.py three H=.25 gap=.001 dt=.0125 && python go.py three H=.125 gap=.001 dt=.05
r9flm-3-b5	mkdir -p out && python go.py boxfloor H=.5 lay=1.4 dt=.05 && python go.py boxfloor H=.5 lay=1.2 tau=1e-4 && python go.py boxfloor H=.5 lay=1.2 tau=1e-3 && python go.py boxfloor H=.5 lay=1.2 tau=1e-2
