gb1	python run9.py glide-box FLAGSHIP cell=.5 dt=.025; python run9.py glide-box FLAGSHIP cell=1 dt=.05; python run9.py glide-box FLAGSHIP cell=1 dt=.025
gb2	python run9.py glide-box FLAGSHIP cell=.25 dt=.05
gb3	python run9.py glide-box FLAGSHIP cell=.25 dt=.025
gd1	python run9.py glide-disc FLAGSHIP cell=1 dt=.05; python run9.py glide-disc FLAGSHIP cell=1 dt=.025; python run9.py glide-disc FLAGSHIP cell=.5 dt=.05; python run9.py glide-disc FLAGSHIP cell=.5 dt=.025; python run9.py glide-disc FLAGSHIP cell=.5 dt=.0125
gd2	python run9.py glide-disc FLAGSHIP cell=.25 dt=.05; python run9.py glide-disc FLAGSHIP cell=.25 dt=.025
sb1	python run9.py spin-box FLAGSHIP cell=.5 dt=.05; python run9.py spin-box FLAGSHIP cell=.5 dt=.025; python run9.py spin-box FLAGSHIP cell=1 dt=.05
sb2	python run9.py spin-box FLAGSHIP cell=.25 dt=.05
sw1	python run9.py sweep-box-x FLAGSHIP cell=.5
sw2	python run9.py sweep-box-t FLAGSHIP cell=.5
sw3	python run9.py sweep-box-x FLAGSHIP cell=1; python run9.py sweep-disc-x FLAGSHIP cell=1; python run9.py sweep-disc-x FLAGSHIP cell=.5
