r10s3d-3-lown	python -W ignore ball.py mot=z H=30. n=6 nl=3 hR=.3 gap=.01 nr=4 na=12 nm=5 -- ns=3 -- ns=2 drop=1e-6
r10s3d-3-lowr	python -W ignore ball.py mot=z H=30. n=6 nl=3 hR=.3 gap=.01 na=12 nm=5 -- ns=2 nr=7 -- ns=2 nr=4 sq=.35 "tau=(1e-12,1e-10)"
r10s3d-3-k1	python -W ignore ball.py mot=x H=60. mat=1e5 ns=2 nr=4 na=12 nm=5 gap=.1 -- n=2 nl=1 hR=.6 -- n=3 nl=2 hR=.5 -- n=4 nl=2 hR=.4
r10s3d-3-k01	python -W ignore ball.py mot=x H=60. mat=1e5 ns=2 nr=4 na=12 nm=5 gap=.01 -- n=2 nl=1 hR=.6 -- n=3 nl=2 hR=.5 -- n=4 nl=2 hR=.4
r10s3d-3-k001	python -W ignore ball.py mot=x H=60. mat=1e5 ns=2 nr=4 na=12 nm=5 gap=.001 -- n=2 nl=1 hR=.6 -- n=3 nl=2 hR=.5 -- n=4 nl=2 hR=.4
r10s3d-3-kz	python -W ignore ball.py mot=z H=30. mat=1e5 ns=2 nr=4 na=12 nm=5 -- gap=.1 n=3 nl=2 hR=.5 -- gap=.01 n=3 nl=2 hR=.5 -- gap=.001 n=3 nl=2 hR=.5 -- gap=.1 n=4 nl=2 hR=.4 -- gap=.01 n=4 nl=2 hR=.4 -- gap=.01 n=2 nl=1 hR=.6
r10s3d-3-kp	python -W ignore ball.py mot=x H=60. mat=1e5 ns=2 nr=4 na=6 nm=5 -- film=none gap=.01 n=3 nl=2 hR=.5 -- film=none gap=.001 n=3 nl=2 hR=.5 -- film=none gap=.01 n=4 nl=2 hR=.4 -- own=0 gap=.01 n=3 nl=2 hR=.5 -- own=0 gap=.01 n=4 nl=2 hR=.4
r10s3d-3-ko	python -W ignore ball.py mot=x H=40. mat=1e5 ns=2 nr=3 na=6 nm=5 -- own=0 gap=.01 n=6 nl=3 hR=.3
r10s3d-3-fr	python -W ignore ball.py mot=x H=24. free=1 ns=2 nr=4 na=12 nm=5 n=4 nl=2 hR=.45 -- mat=0. -- mat=.1 -- mat=1. -- mat=10. -- mat=1e4 -- mat=1. own=0
r10s3d-3-ks	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=6 nm=5 gap=.01 -- mat=1. n=3 nl=2 hR=.5 -- mat=1. n=4 nl=2 hR=.4 -- mat=10. n=3 nl=2 hR=.5 -- mat=10. n=4 nl=2 hR=.4 -- mat=1e5 n=4 nl=2 hR=.4 skin=table
r10s3d-3-eg	python -W ignore ball.py ns=2 nr=4 na=12 nm=5 skin=table free=1 H=24. "axes=(1.3,1.,.8)" n=4 nl=2 hR=.45 -- mot=x -- mot=z -- mot=x mat=1e4
r10s3d-3-ew	python -W ignore ball.py ns=2 nr=4 na=6 nm=5 skin=table H=40. "axes=(1.3,1.,.8)" gap=.01 -- mot=x n=3 nl=2 hR=.5 -- mot=x n=4 nl=2 hR=.4 -- mot=z n=3 nl=2 hR=.5 -- mot=z n=4 nl=2 hR=.4 -- mot=z n=6 nl=3 hR=.3
r10s3d-3-ef	python -W ignore ball.py ns=2 nr=4 na=6 nm=5 skin=table H=40. "axes=(1.3,1.,.8)" gap=.01 -- mot=x n=6 nl=3 hR=.3
r10s3d-3-odd	python -W ignore ball.py mot=x sym=0 spin=.7 tilt=.45 n=2 nl=1 hR=.7 H=24. ns=2 nm=5 nr=3 na=6 grR=1.8 -- gap=.1 -- gap=.01
r10s3d-3-ns3	python -W ignore ball.py mot=x H=60. n=4 nl=2 hR=.4 nr=4 na=12 nm=5 ns=3 -- gap=.1 -- gap=.01
