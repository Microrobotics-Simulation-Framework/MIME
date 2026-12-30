r9flm-9-a	mkdir -p out && python go.py strand H=.25 dt=.05 && python go.py strand H=.25 dt=.025 && python go.py strand H=.25 gap=.001 dt=.05 && python go.py strand H=.25 gap=.001 dt=.025
r9flm-9-b	mkdir -p out && python go.py pair H=.5 dt=.05 && python go.py pair H=.5 dt=.025 && python go.py pair H=.25 dt=.05 && python go.py glide H=.5 dt=.05 && python go.py glide H=.5 dt=.025 && python go.py spin H=.5 dt=.05 && python go.py spin H=.5 dt=.025
r9flm-9-c	mkdir -p out && python go.py three H=.25 gap=.01 dt=.05 && python go.py three H=.25 gap=.001 dt=.05
