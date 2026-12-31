r10sp2-2-z1	python -W ignore sph3.py -- hR=.6 hP=.45 "hD=(.25,.35,.4)" -- hR=.4 hP=.3 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" na=9 nr=6 nm=6 -- hR=.4 hP=.3 na=9 nr=6 nm=6
r10sp2-2-z1f	python -W ignore sph3.py hR=.27 hP=.2 "hD=(.1,.13,.16,.18,.2,.23)" grR=1.4 -- na=5 -- na=8 nr=6 nm=6
r10sp2-2-z01	python -W ignore sph3.py delta=.01 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" hP0=.12 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" hP0=.12 na=9 nr=6 nm=6 -- hR=.4 hP=.3 hP0=.08 na=9 nr=6 nm=6
r10sp2-2-z01f	python -W ignore sph3.py delta=.01 hR=.27 hP=.2 hP0=.053 "hD=(.1,.13,.16,.18,.2,.23)" grR=1.4 -- na=5 -- na=8 nr=6 nm=6
r10sp2-2-x1	python -W ignore sph3.py mot=x H=60. Hz=60. -- hR=.6 hP=.45 "hD=(.25,.35,.4)" -- hR=.4 hP=.3 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" na=9 nr=6 nm=6 -- hR=.4 hP=.3 na=9 nr=6 nm=6
r10sp2-2-x1f	python -W ignore sph3.py mot=x H=60. Hz=60. hR=.27 hP=.2 "hD=(.1,.13,.16,.18,.2,.23)" grR=1.4 -- na=5 -- na=8 nr=6 nm=6
r10sp2-2-x01	python -W ignore sph3.py mot=x H=60. Hz=60. delta=.01 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" hP0=.12 -- hR=.6 hP=.45 "hD=(.25,.35,.4)" hP0=.12 na=9 nr=6 nm=6 -- hR=.4 hP=.3 hP0=.08 -- hR=.4 hP=.3 hP0=.08 na=9 nr=6 nm=6
r10sp2-2-x01f	python -W ignore sph3.py mot=x H=60. Hz=60. delta=.01 hR=.27 hP=.2 hP0=.053 "hD=(.1,.13,.16,.18,.2,.23)" grR=1.4 -- na=5 -- na=8 nr=6 nm=6
r10sp2-2-flt	python -W ignore sph3.py hR=.4 hP=.3 -- degpi=1 -- degpi=1 na=9 nr=6 nm=6 -- na=2 nr=2 nm=2 -- na=3 nr=3 nm=3 -- degh=5 delta=.01 hP0=.08 -- degh=1 delta=.01 hP0=.08 -- slope=0 mot=x delta=.01 hP0=.08 H=60. Hz=60. -- delta=.01 -- delta=.01 mot=x H=60. Hz=60. -- delta=.01 mot=x phi=0 H=60. Hz=60.
r10sp2-2-rot	python -W ignore sph3.py sym=0 hR=.6 hP=.45 "hD=(.25,.35,.4)" H=8. Hz=8. -- na=6 -- "rot=(.3,.4,.2)" -- "rot=(.3,.8,.2)" -- "rot=(.3,1.2,.2)" -- "rot=(.3,1.5708,.2)" -- "rot=(1.,1.5708,.6)" -- "rot=(.3,1.5708,.2)" na=9 nr=6 nm=6 -- na=9 nr=6 nm=6
r10sp2-2-rofl	python -W ignore sph3.py sym=0 hR=.6 hP=.45 "hD=(.25,.35,.4)" H=8. Hz=8. degpi=1 -- na=6 -- "rot=(.3,.8,.2)" -- "rot=(.3,1.5708,.2)"
r10sp2-2-shi	python -W ignore sph3.py sym=0 hR=.6 hP=.45 "hD=(.25,.35,.4)" H=8. Hz=8. -- "cen=(.15,0,0)" -- "cen=(.3,0,0)" -- "cen=(.45,0,0)" -- "cen=(.6,0,0)" -- "cen=(.3,.3,0)" -- "cen=(.2,.35,0)"
