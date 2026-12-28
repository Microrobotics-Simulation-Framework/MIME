f1	python -W ignore own.py 1 clog 2; python -W ignore own.py .5 clog 2
f2	python -W ignore own.py 1 film .3; python -W ignore own.py 1 film 30; python -W ignore own.py .5 film .3; python -W ignore own.py .5 film 30
f3	python -W ignore own.py 1 skin 1 opt:eps=1e-9; python -W ignore own.py 1 skin 1 opt:eps=1e-7; python -W ignore own.py 1 skin 1 opt:eps=1e-5; python -W ignore own.py 1 skin 100 opt:eps=1e-9; python -W ignore own.py 1 skin 100 opt:eps=1e-7; python -W ignore own.py 1 skin 100 opt:eps=1e-5; python -W ignore own.py .5 skin 1 opt:eps=1e-9; python -W ignore own.py .5 skin 1 opt:eps=1e-7; python -W ignore own.py .5 skin 1 opt:eps=1e-5; python -W ignore own.py .5 skin 100 opt:eps=1e-9; python -W ignore own.py .5 skin 100 opt:eps=1e-7; python -W ignore own.py .5 skin 100 opt:eps=1e-5
f4	python -W ignore own.py 1 slip 1 1e3; python -W ignore own.py 1 slip 1 1e5; python -W ignore own.py 1 slip 1 1e7
f5	python -W ignore own.py .5 slip 1 1e5; python -W ignore own.py 1 slip 1e6 1e6
