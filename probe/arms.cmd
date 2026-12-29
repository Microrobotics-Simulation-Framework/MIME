H0	python -W ignore two.py out.jsonl 3519945249 c4 k=.1,f=.5
H1	python -W ignore two.py out.jsonl 3519945249 b4 k=.1,f=.5
H2	python -W ignore two.py out.jsonl 3519945249 r5 k=.1,f=.5
H3	python -W ignore two.py out.jsonl 3519945249 b3/b6 k=.1,f=.5
H4	python -W ignore two.py out.jsonl 3519945249 s14 k=.1,f=.5
b30	python -W ignore two.py out.jsonl 3519945249 b3/b4/b6/b9 k=.0333
half	python -W ignore two.py out.jsonl 3519945249 c2/s3/b10/o15 k=.1,ls=half
nols	python -W ignore two.py out.jsonl 3519945249 c2/s3/b10/o15 k=.1,ls=none
outa	python -W ignore films.py out.jsonl k=.1,ng=8,gr=.1 tee:0.0813:1e+06:1e+06:53.3:0.238 wave:5.84e-06:84.6:4.69e+03:0.0154 rr:1e-4:100:1e4:0.1
outb	python -W ignore films.py out.jsonl k=.1,ng=9,qp=.6 tee:0.0813:1e+06:1e+06:53.3:0.238 wave:5.84e-06:84.6:4.69e+03:0.0154 rr:1e-4:100:1e4:0.1
outc	python -W ignore films.py out.jsonl k=.1,gz=0.5 tee:0.0813:1e+06:1e+06:53.3:0.238 wave:5.84e-06:84.6:4.69e+03:0.0154 rr:1e-4:100:1e4:0.1
cor	python -W ignore films.py out.jsonl k=.1,f=.5 pass:0.00213:1.67e+03:1.41e+03:-0.0125 pass:0.0005:300:3000:-0.003 pass:0.02:300:3000:-0.02 wedge:0.0134:3.24e+03:486:0.136
corw	python -W ignore films.py out.jsonl k=.1 pass:0.0005:300:3000:-0.003 pass:0.02:300:3000:-0.02
stif	python -W ignore films.py out.jsonl k=.1 duo:1e-3:1e6:1e6:.5 duo:1e-5:1e6:1e6:.5 rr:1e-3:1e6:1e6:0 rr:1e-5:1e6:1e6:0
