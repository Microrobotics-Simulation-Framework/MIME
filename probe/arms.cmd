k0	python -W ignore jud3.py out.jsonl 1 discs:0.0026:1.46e+04:4.61e+04 discb:6.16e-06:143:11.2 ring:2.2e-06:68.7 discb:1e-6:1e4:100
k1	python -W ignore jud3.py out.jsonl 1 discb:0.0238:36.4:22 ring:0.0154:2.5e+04 tilt:0.00125:2.98e-06:1.19e+03 post:0.000271:5.26e+03
k2	python -W ignore jud3.py out.jsonl 1 ring:1.05e-05:379 tilt:0.000221:0.00348:1.18e+05 disc:0.00803:1.4e+04 post:0.00047:1.46e+04
k3	python -W ignore jud3.py out.jsonl 1 tilt:0.0187:0.0241:2.94e+03 disc:1.53e-05:589 ring:.03:100 post:0.0281:6.55e+03
k4	python -W ignore jud3.py out.jsonl 1 disc:0.0797:1.75e+04 discs:0.00304:87.4:1.95e+04 ring:1e-3:100
k5	python -W ignore jud3.py out.jsonl 1 discs:8.1e-05:3.91e+03:7.98e+03 discb:0.0332:1.89e+04:4.59e+03 disc:1e-6:100
fn	python -W ignore att.py out.jsonl q=1.6/1.2,qp=.7,ng=8,nl=2 edge:1e-4:100:1e3:0.005 edge:1e-4:100:1e3:0 edge:1e-4:100:1e3:-.01
cu0	python -W ignore att.py out.jsonl q=1.6/1.2 cup:1e-3:100 cup:1e-3:1e4 cup:.1:100 cup:.03:1e3
cu1	python -W ignore att.py out.jsonl q=1.6/1.2 cup:1e-5:100 cup:1e-5:1e4 cup:.1:100 cup:.03:1e3
wh	python -W ignore att.py out.jsonl q=1.6/1.2,f=.5,qp=.8 wave:.00631:100:1e3:.05 wave:1e-5:100:1e3:.05
te	python -W ignore att.py out.jsonl q=1.6/1.2,f=.5,qp=.7,nl=2,ng=6 tee:0.00631:100:1e3:300:0.00631
ts	python -W ignore att.py out.jsonl q=1.6/1.2 tee:0.00631:1e6:1e6:1e6:0.00631 tee:0.00631:300:300:300:0.00631 tee:0.00631:100:1e3:300:0.3 tee:5.43e-05:42.4:42.4:42.4:5.11e-05
tm	python -W ignore att.py out.jsonl q=1.6/1.2,marks=none tee:0.00631:100:1e3:300:0.00631 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
