rr3	python -W ignore films.py out.jsonl k=.333 rr:1e-2:100:1e4:0 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
duo3	python -W ignore films.py out.jsonl k=.333 duo:1e-2:100:1e3:.5 duo:1e-3:100:1e3:.5 duo:1e-4:100:1e3:.5 duo:1e-5:100:1e3:.5
post3	python -W ignore films.py out.jsonl k=.333 post:1e-2:1.5e4 post:5e-4:1.5e4 post:1e-5:1.5e4
tee3	python -W ignore films.py out.jsonl k=.333 tee:1e-2:2.49e+03:42.4:198:1e-2 tee:1e-3:2.49e+03:42.4:198:1e-3 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
mix3	python -W ignore films.py out.jsonl k=.333 edge:1e-4:100:1e3:0 edge:1e-4:100:1e3:.05 wedge:3.45e-05:861:114:-0.0222 pass:0.00213:1.67e+03:1.41e+03:-0.0125 wave:1e-2:100:1e3:.05 wave:1e-3:100:1e3:.05
rr10	python -W ignore films.py out.jsonl k=.1 rr:1e-2:100:1e4:0 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
duo10	python -W ignore films.py out.jsonl k=.1 duo:1e-2:100:1e3:.5 duo:1e-3:100:1e3:.5 duo:1e-4:100:1e3:.5 duo:1e-5:100:1e3:.5
post10	python -W ignore films.py out.jsonl k=.1 post:1e-2:1.5e4 post:5e-4:1.5e4 post:1e-5:1.5e4
tee10	python -W ignore films.py out.jsonl k=.1 tee:1e-2:2.49e+03:42.4:198:1e-2 tee:1e-3:2.49e+03:42.4:198:1e-3 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
mix10	python -W ignore films.py out.jsonl k=.1 edge:1e-4:100:1e3:0 edge:1e-4:100:1e3:.05 wedge:3.45e-05:861:114:-0.0222 pass:0.00213:1.67e+03:1.41e+03:-0.0125 wave:1e-2:100:1e3:.05 wave:1e-3:100:1e3:.05
rr30	python -W ignore films.py out.jsonl k=.0333 rr:1e-2:100:1e4:0 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 rr:1e-5:100:1e4:0 rr:1e-6:100:1e4:0
duo30	python -W ignore films.py out.jsonl k=.0333 duo:1e-2:100:1e3:.5 duo:1e-3:100:1e3:.5 duo:1e-4:100:1e3:.5 duo:1e-5:100:1e3:.5
post30	python -W ignore films.py out.jsonl k=.0333 post:1e-2:1.5e4 post:5e-4:1.5e4 post:1e-5:1.5e4
tee30	python -W ignore films.py out.jsonl k=.0333 tee:1e-2:2.49e+03:42.4:198:1e-2 tee:1e-3:2.49e+03:42.4:198:1e-3 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
mix30	python -W ignore films.py out.jsonl k=.0333 edge:1e-4:100:1e3:0 edge:1e-4:100:1e3:.05 wedge:3.45e-05:861:114:-0.0222 pass:0.00213:1.67e+03:1.41e+03:-0.0125 wave:1e-2:100:1e3:.05 wave:1e-3:100:1e3:.05
none	python -W ignore films.py out.jsonl k=.1,lad=0 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 duo:1e-3:100:1e3:.5 post:5e-4:1.5e4 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
drop	python -W ignore films.py out.jsonl k=.1,drop=4 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 duo:1e-3:100:1e3:.5 post:5e-4:1.5e4 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
r3	python -W ignore films.py out.jsonl k=.1,r=3 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 duo:1e-3:100:1e3:.5 post:5e-4:1.5e4 tee:5.43e-05:2.49e+03:42.4:198:5.11e-05
soft	python -W ignore films.py out.jsonl k=.1,bod=0 rr:1e-3:100:1e4:0 rr:1e-4:100:1e4:0 duo:1e-3:100:1e3:.5 post:5e-4:1.5e4
