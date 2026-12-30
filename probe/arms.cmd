r9two-2-t	mkdir -p out && python go.py three H=.125 gap=.01 dt=.025 two=1
r9two-2-b	mkdir -p out && python go.py boxfloor H=.25 lay=.8 dt=.05 two=1 && python go.py boxfloor H=.25 lay=.8 dt=.025 two=1
