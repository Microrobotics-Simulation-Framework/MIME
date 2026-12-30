gdisca	python run9.py glide-disc FLAGSHIP cell=1 dt=0.05; python run9.py glide-disc FLAGSHIP cell=1 dt=0.025; python run9.py glide-disc FLAGSHIP cell=0.5 dt=0.05; python run9.py glide-disc FLAGSHIP cell=0.5 dt=0.025; python run9.py glide-disc HARD cell=0.5 dt=0.05
gdiscb	python run9.py glide-disc FLAGSHIP cell=0.25 dt=0.05; python run9.py glide-disc HARD cell=0.5 dt=0.025
gboxa	python run9.py glide-box FLAGSHIP cell=1 dt=0.05; python run9.py glide-box FLAGSHIP cell=1 dt=0.025; python run9.py glide-box FLAGSHIP cell=0.5 dt=0.05; python run9.py glide-box FLAGSHIP cell=0.5 dt=0.025; python run9.py glide-box HARD cell=0.5 dt=0.05
gboxb	python run9.py glide-box FLAGSHIP cell=0.25 dt=0.05; python run9.py glide-box HARD cell=0.5 dt=0.025
sboxa	python run9.py spin-box FLAGSHIP cell=1 dt=0.05; python run9.py spin-box FLAGSHIP cell=1 dt=0.025; python run9.py spin-box FLAGSHIP cell=0.5 dt=0.05; python run9.py spin-box FLAGSHIP cell=0.5 dt=0.025; python run9.py spin-box HARD cell=0.5 dt=0.05
sboxb	python run9.py spin-box FLAGSHIP cell=0.25 dt=0.05; python run9.py spin-box HARD cell=0.5 dt=0.025
sdisca	python run9.py spin-disc FLAGSHIP cell=1 dt=0.05; python run9.py spin-disc FLAGSHIP cell=1 dt=0.025; python run9.py spin-disc FLAGSHIP cell=0.5 dt=0.05; python run9.py spin-disc FLAGSHIP cell=0.5 dt=0.025; python run9.py spin-disc HARD cell=0.5 dt=0.05
sdiscb	python run9.py spin-disc FLAGSHIP cell=0.25 dt=0.05; python run9.py spin-disc HARD cell=0.5 dt=0.025
ctl	python run9.py spin-box FLAGSHIP cell=.5 dt=.05 h0=.05; python run9.py glide-box FLAGSHIP cell=.5 dt=.05 fault=skew T=.4; python run9.py glide-disc FLAGSHIP cell=.5 dt=.0125; python run9.py glide-box FLAGSHIP cell=.5 dt=.0125
s1	python run9.py sweep-box-x FLAGSHIP cell=1; python run9.py sweep-box-x FLAGSHIP cell=.5
s2	python run9.py sweep-box-t FLAGSHIP cell=1; python run9.py sweep-box-t FLAGSHIP cell=.5
s3	python run9.py sweep-disc-x FLAGSHIP cell=1; python run9.py sweep-disc-x FLAGSHIP cell=.5; python run9.py sweep-disc-x FLAGSHIP cell=.25 places=16; python run9.py sweep-disc-x REST cell=.5 places=16; python run9.py sweep-disc-x REST cell=1 places=16
s4	python run9.py sweep-box-x REST cell=1 places=16; python run9.py sweep-box-x REST cell=.5 places=16; python run9.py sweep-box-t REST cell=.5 places=16
s5	python run9.py glide-box-floor FLAGSHIP cell=.5 dt=.05; python run9.py glide-box-floor FLAGSHIP cell=.5 dt=.025; python run9.py glide-box-floor FLAGSHIP cell=1 dt=.05; python run9.py glide-box-floor FLAGSHIP cell=.25 dt=.05
s6	python run9.py sweep-box-x FLAGSHIP cell=.25 places=16 zoom=0
