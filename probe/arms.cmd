r10sp2-1-a	python -W ignore sph3.py hR=.6 hP=.45 "hD=(.25,.35,.4)" -- H=12. Hz=12. -- H=24. -- mot=x H=12. Hz=12. -- mot=x -- mot=x H=40. Hz=40.
r10sp2-1-b	python -W ignore sph3.py spec=1 "tau=(1e-13,1e-11,1e-9)" -- mot=z -- mot=x -- mot=x phi=0 con=0 -- mot=x phi=0 -- phi=0
r10sp2-1-c	python -W ignore sph3.py spec=1 "tau=(1e-13,1e-11,1e-9)" delta=.01 hP0=.08 -- mot=z -- mot=x -- mot=x phi=0 con=0 -- mot=x phi=0 -- phi=0
