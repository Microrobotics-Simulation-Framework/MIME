r10s3d-2-xg1	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=12 nm=6 -- gap=.1 n=2 nl=1 hR=.6 -- gap=.1 n=3 nl=2 hR=.5 -- gap=.1 n=4 nl=2 hR=.4
r10s3d-2-xg01	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=12 nm=6 -- gap=.01 n=2 nl=1 hR=.6 -- gap=.01 n=3 nl=2 hR=.5 -- gap=.01 n=4 nl=2 hR=.4
r10s3d-2-xg001	python -W ignore ball.py mot=x H=60. ns=2 nr=4 na=12 nm=6 -- gap=.001 n=2 nl=1 hR=.6 -- gap=.001 n=3 nl=2 hR=.5 -- gap=.001 n=4 nl=2 hR=.4
r10s3d-2-zg	python -W ignore ball.py mot=z H=30. ns=2 nr=4 na=12 nm=6 n=3 nl=2 hR=.5 -- gap=.1 -- gap=.01 -- gap=.001 -- gap=.1 n=2 nl=1 hR=.6 -- gap=.01 n=2 nl=1 hR=.6 -- gap=.1 n=4 hR=.4 -- gap=.01 n=4 hR=.4
r10s3d-2-xf1	python -W ignore ball.py mot=x H=60. n=6 nl=3 hR=.3 gap=.1 ns=2 -- nr=4 na=12 nm=6
r10s3d-2-xf01	python -W ignore ball.py mot=x H=60. n=6 nl=3 hR=.3 gap=.01 ns=2 -- nr=4 na=12 nm=6
r10s3d-2-xf001	python -W ignore ball.py mot=x H=60. n=6 nl=3 hR=.3 gap=.001 ns=2 -- nr=4 na=12 nm=6
r10s3d-2-zf	python -W ignore ball.py mot=z H=30. n=6 nl=3 hR=.3 ns=2 nr=4 na=12 nm=6 -- gap=.1 -- gap=.01
r10s3d-2-con	python -W ignore ball.py mot=x H=60. film=con ns=2 nm=5 -- n=3 nl=2 hR=.5 gap=.001 -- n=4 nl=2 hR=.4 gap=.01 -- n=4 nl=2 hR=.4 gap=.001 -- n=6 nl=3 hR=.3 gap=.01 -- n=6 nl=3 hR=.3 gap=.001
r10s3d-2-tilt	python -W ignore ball.py mot=x H=60. ns=2 nm=5 n=3 nl=2 hR=.5 -- tilt=.2618 gap=.1 -- tilt=.2618 gap=.01 -- tilt=.2618 gap=.001 -- tilt=.1 gap=.01 -- tilt=.4 gap=.01
r10s3d-2-tab	python -W ignore ball.py mot=x H=60. ns=2 nm=5 nr=4 skin=table -- n=3 nl=2 hR=.5 gap=.1 tilt=.2618 -- n=3 nl=2 hR=.5 gap=.01 tilt=.2618 -- n=4 nl=2 hR=.4 gap=.01 -- n=6 nl=3 hR=.3 gap=.1 -- n=6 nl=3 hR=.3 gap=.01
r10s3d-2-pl	python -W ignore ball.py mot=x H=60. ns=2 nm=5 n=4 nl=2 hR=.4 -- pw=1 gap=.1 -- pw=1 gap=.01 -- film=none gap=.1 -- film=none gap=.01 -- gw=plain gap=.01 -- gw=plain gap=.001
