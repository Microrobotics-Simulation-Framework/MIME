r10sp2-3-a	python -W ignore sph3.py a=1280. H=12. Hz=12. hR=.4 hP=.3 cg=1 -- "hD=(.02,.03,.045,.07,.1,.15,.2,.25)" hz0=.03 -- "hD=(.02,.03,.045,.07,.1,.15,.2,.25)" -- hz0=.03 -- "hD=(.02,.03,.045,.07,.1,.15,.2,.25)" hz0=.03 na=9 nr=6 nm=6 -- "hD=(.02,.03,.045,.07,.1,.15,.2,.25)" delta=None
r10sp2-3-b	python -W ignore sph3.py a=1280. H=12. Hz=12. hR=.4 hP=.3 "hD=(.02,.03,.045,.07,.1,.15,.2,.25)" hz0=.03 -- l0=.4 chi0=.5 -- phi=0 -- delta=.01 hP0=.08 -- delta=.01 hP0=.08 phi=0
r10sp2-3-c	python -W ignore sph3.py a=1280. H=12. Hz=12. hR=.27 hP=.2 "hD=(.013,.02,.03,.04,.05,.07,.1,.13,.15,.18,.2)" hz0=.02 grR=1.4 na=5 -- delta=.1
r10sp2-3-d	python -W ignore sph3.py cg=1 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" spec=1 -- hR=.4 hP=.3 -- mot=x -- mot=x delta=.01 hP0=.08 -- delta=.01 hP0=.08
r10sp2-3-e	python -W ignore sph3.py delta=.001 spec=1 "tau=(1e-13,1e-11)" hP0=.025 -- mot=z -- mot=x H=60. Hz=60. -- hP0=.05 -- mot=x hP0=.05 H=60. Hz=60.
