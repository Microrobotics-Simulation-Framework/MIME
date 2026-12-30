r9rul-p8	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.05 tip=0 gp=8
r9rul-p12	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.05 tip=0 gp=12
r9rul-h0	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.05 tip=0 h0=.05
r9rul-t3	mkdir -p out && python long.py box .25 glide .05 1.6 0 100 .3
r9rul-r1	mkdir -p out && for d in .05 .025 .0125; do python run9.py glide-disc FLAGSHIP cell=.5 dt=$d tip=0 ring=.1; python run9.py glide-disc FLAGSHIP cell=.25 dt=$d tip=0 ring=.1; done
r9rul-r2	mkdir -p out && for d in .05 .025 .0125; do for c in .5 .25; do python resid.py add asis run9.py glide-disc FLAGSHIP cell=$c dt=$d ring=.1; done; done
r9rul-r3	mkdir -p out && for d in .00625; do for c in .5 .25; do python run9.py glide-disc FLAGSHIP cell=$c dt=$d tip=0 ring=.1; done; done
