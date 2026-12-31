r10s3d-6-th5	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=6 nm=5 gap=.01 "rings=(1.015,1.05,1.13,1.4)" n=3 hR=.5 "tau=(1e-11,1e-12,1e-13,1e-14)" -- mat=1e5
r10s3d-6-th3	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=6 nm=5 gap=.01 n=3 hR=.5 mat=1e3 -- "rings=(1.015,1.05,1.13,1.4)" "tau=(1e-11,1e-12,1e-13)" -- nl=2
r10s3d-6-eg	python -W ignore ball.py ns=2 nr=4 na=12 nm=5 skin=table free=1 H=24. "axes=(1.3,1.,.8)" n=4 nl=2 hR=.45 mot=x mat=1e4
r10s3d-6-ew	python -W ignore ball.py ns=2 nr=4 na=6 nm=5 skin=table H=40. gap=.01 mot=x mat=1e5 n=4 nl=2 hR=.4 -- "axes=(1.3,1.,.8)" -- H=60.
