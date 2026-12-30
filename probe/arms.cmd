r9two-1-t	mkdir -p out && python go.py three H=.25 gap=.01 dt=.025 two=1 && python go.py three H=.25 gap=.01 dt=.025
r9two-1-u	mkdir -p out && python go.py three H=.25 gap=.01 dt=.0125 two=1
r9two-1-v	mkdir -p out && python go.py three H=.25 gap=.001 dt=.05 two=1 && python go.py three H=.25 gap=.001 dt=.025 two=1
r9two-1-p	mkdir -p out && python go.py pair H=.25 dt=.05 two=1 && python go.py pair H=.25 dt=.025 two=1 && python go.py pair H=.5 dt=.05 rho=1000 h0=.007 two=1 && python go.py pair H=.5 dt=.025 rho=1000 h0=.007 two=1
r9two-1-g	mkdir -p out && python go.py glide H=.5 dt=.05 two=1 && python go.py glide H=.5 dt=.025 two=1 && python go.py glide H=.5 dt=.05 && python go.py glide H=.5 dt=.025
r9two-1-b	mkdir -p out && python go.py boxfloor H=.5 lay=1.2 dt=.05 two=1 && python go.py boxfloor H=.5 lay=1.2 dt=.025 two=1 && python go.py boxfloor H=.5 lay=1.2 dt=.0125 two=1
r9two-1-f	mkdir -p out && python go.py three H=.25 gap=.01 dt=.05 two=1 fault=once && python go.py three H=.25 gap=.01 dt=.05 two=1 fault=skew
