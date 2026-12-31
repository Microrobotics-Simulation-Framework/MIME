r10s3d-5-kz	python -W ignore ball.py mot=z H=30. ns=2 nr=4 na=12 nm=5 gap=.001 n=3 nl=2 hR=.5 "tau=(1e-13,1e-12)" -- mat=1e6 -- mat=1e7
r10s3d-5-th	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=6 nm=5 gap=.01 "rings=(1.015,1.05,1.13,1.4)" -- mat=1e5 n=3 hR=.5 -- n=3 hR=.5 -- mat=1e5 n=4 hR=.4
r10s3d-5-eg	python -W ignore ball.py ns=2 nr=4 na=12 nm=5 skin=table free=1 H=24. "axes=(1.3,1.,.8)" n=4 nl=2 hR=.45 mot=x -- mat=1e4 -- mat=0.
r10s3d-5-ew	python -W ignore ball.py ns=2 nr=4 na=6 nm=5 skin=table H=40. "axes=(1.3,1.,.8)" gap=.01 mot=x -- mat=1e5 n=3 nl=2 hR=.5 -- mat=1e5 n=4 nl=2 hR=.4 -- n=4 nl=2 hR=.4
r10s3d-5-n8	python -W ignore ball.py mot=x H=40. ns=2 nm=5 nr=4 n=8 nl=2 hR=.4 gap=.1
