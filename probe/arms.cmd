ju0	python -W ignore jud.py out.jsonl pads:.001:100 floor:1e-4:1e6 disc:1e-6:100 discb:1e-5:100:1e4 short:.001:1e-6:100 post:1e-3:1e4 tilt:.01:1e-5:100 ring:1e-3:100
ju1	python -W ignore jud.py out.jsonl pads:1e-6:100 disc:1e-3:1e6 discs:1e-4:100:1e4 short:.01:1e-4:100 corner:.5:1e-5:100:1e6 post:.0005:1.46e4 ring:.03:100 ring:1e-5:2.5e4
h7	python -W ignore att.py out.jsonl q=1.6/1.1,f=.5,qp=.8 pass:0.00213:1.67e+03:1.41e+03:-0.0125 pass:8.88e-05:870:1e+06:0.000154
h8	python -W ignore att.py out.jsonl q=1.6/1.1,f=.5,qp=.8 edge:0.096:99.7:778:-0.02 edge:0.000851:1.03e+03:332:-0.087
h9	python -W ignore att.py out.jsonl q=1.6/1.1,f=.5,qp=.8 cup:0.00481:1e+06 cup:0.000154:3.44e+03
p0	python -W ignore att.py out.jsonl q=1.6/1.1,qp=.8,nl=2,ng=6 duo:0.0157:3.78e+03:1e+06:0.815 rr:0.0526:4.91e+03:1e+06:0.876
p1	python -W ignore att.py out.jsonl q=1.6/1.1,qp=.8,nl=2,ng=6 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05 tri:0.00105:139:482:3.29e+03
p2	python -W ignore att.py out.jsonl q=1.6/1.1,qp=.8,nl=2,ng=6 pass:2.24e-05:2.33e+03:116:-0.0407 edge:8.55e-06:1e+06:6.92e+03:0.0425
nm	python -W ignore att.py out.jsonl q=1.6/1.1,marks=none rr:1e-4:100:1e4:.3 rr:1e-6:100:1e4:.3 wedge:1e-5:100:1e6:.1
l4	python -W ignore att.py out.jsonl q=1.6/1.2,marks=.2/.04/.008/.0016 wedge:1e-3:100:1e4:.1 pass:1e-3:100:1e4:-1e-7 rr:1e-3:100:1e4:.3 wedge:1e-4:100:1e4:.1 pass:1e-4:100:1e4:-1e-7 rr:1e-4:100:1e4:.3 wedge:1e-5:100:1e4:.1 pass:1e-5:100:1e4:-1e-7 rr:1e-5:100:1e4:.3 wedge:1e-6:100:1e4:.1 pass:1e-6:100:1e4:-1e-7 rr:1e-6:100:1e4:.3 wedge:1e-7:100:1e4:.1 pass:1e-7:100:1e4:-1e-7 rr:1e-7:100:1e4:.3
l8	python -W ignore att.py out.jsonl q=1.6/1.2,marks=.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6 wedge:1e-3:100:1e4:.1 pass:1e-3:100:1e4:-1e-7 rr:1e-3:100:1e4:.3 wedge:1e-4:100:1e4:.1 pass:1e-4:100:1e4:-1e-7 rr:1e-4:100:1e4:.3 wedge:1e-5:100:1e4:.1 pass:1e-5:100:1e4:-1e-7 rr:1e-5:100:1e4:.3 wedge:1e-6:100:1e4:.1 pass:1e-6:100:1e4:-1e-7 rr:1e-6:100:1e4:.3 wedge:1e-7:100:1e4:.1 pass:1e-7:100:1e4:-1e-7 rr:1e-7:100:1e4:.3
l10	python -W ignore att.py out.jsonl q=1.6/1.2,marks=.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6/5.12e-7/1.02e-7 wedge:1e-6:100:1e4:.1 pass:1e-6:100:1e4:-1e-7 rr:1e-6:100:1e4:.3 wedge:1e-7:100:1e4:.1 pass:1e-7:100:1e4:-1e-7 rr:1e-7:100:1e4:.3 wedge:1e-8:100:1e4:.1 pass:1e-8:100:1e4:-1e-7 rr:1e-8:100:1e4:.3
fa	python -W ignore att.py out.jsonl q=1.6/1.2,marks=.2/.04/.008/.0016/.00032/6.4e-5/1.28e-5/2.56e-6 duo:1.5:100:1e3:.2 rr:1:100:1e3:.3
fn	python -W ignore att.py out.jsonl q=1.6/1.2,marks=none duo:1.5:100:1e3:.2 rr:1:100:1e3:.3
v0	python -W ignore att.py out.jsonl q=1.6/1.1 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05 edge:8.55e-06:1e+06:6.92e+03:0.0425
v1	python -W ignore att.py out.jsonl q=1.6/1.1 tee:2.01e-06:5.01e+03:2.41e+03:1.03e+03:1.49e-06
v2	python -W ignore att.py out.jsonl q=1.6/1.1,f=.5,qp=.8 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
q0	python -W ignore att.py out.jsonl q=1.6/1.1,f=.5,qp=.5,ng=6,nl=2 tee:0.0813:1e+06:1e+06:53.3:0.238
