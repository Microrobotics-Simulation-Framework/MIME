r9rul-q1	mkdir -p out && python go.py pair H=.5 dt=.05 step=rule out=q1 && python go.py pair H=.5 dt=.025 step=rule out=q2
r9rul-q3	mkdir -p out && python go.py pair H=.5 dt=.0125 step=rule out=q3
r9rul-q4	mkdir -p out && python go.py pair H=.25 dt=.05 step=rule out=q4 && python go.py pair H=.25 dt=.025 step=rule out=q5
r9rul-q6	mkdir -p out && python go.py pair H=.5 dt=.05 step=rule n=256 out=q6 && python go.py pair H=.5 dt=.05 step=stage out=q7
r9rul-q8	mkdir -p out && python go.py pair H=.5 dt=.05 step=rule fault=skew T=.6 out=q8
