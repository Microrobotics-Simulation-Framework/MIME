c1	python det.py glide-box .125 .05 T=.6 weak=2.5e-6
c2	python det.py vtb .125 .05 T=.6 weak=2.5e-6
l1	python det.py nsL .25 .05 T=3 weak=1e-5
l2	python det.py ntB .25 .05 T=1.5 weak=5e-6
hd	python det.py vtbH .25 .05 T=.6 weak=1e-5; python det.py ntbH .25 .05 T=.6 weak=1e-5
q1	python grow.py spin-box .25 .05 8
q2	python grow.py spin-box .25 .05 8 weak=1e-5
q3	python grow.py glide-box .25 .05 3; python grow.py glide-box .25 .05 3 weak=1e-5
q4	python grow.py glide-box .25 .05 3 film=0
