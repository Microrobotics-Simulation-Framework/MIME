r00	python run.py ref rest 90210 fir00,slr08,thr08,ror04 .5,.4
r01	python run.py ref rest 90210 fir01,slr09,thr09,ror05 .5,.4
r02	python run.py ref rest 90210 fir02,slr10,clr00,por00 .5,.4
r03	python run.py ref rest 90210 fir03,slr11,clr01,por01 .5,.4
r04	python run.py ref rest 90210 fir04,edr00,clr02,por02 .5,.4
r05	python run.py ref rest 90210 fir05,edr01,clr03,por03 .5,.4
r06	python run.py ref rest 90210 fir06,edr02,clr04,por04 .5,.4
r07	python run.py ref rest 90210 fir07,edr03,clr05,por05 .5,.4
r08	python run.py ref rest 90210 fir08,edr04,clr06,mar00 .5,.4
r09	python run.py ref rest 90210 fir09,edr05,clr07,mar01 .5,.4
r10	python run.py ref rest 90210 fir10,edr06,bir00,mar02 .5,.4
r11	python run.py ref rest 90210 fir11,edr07,bir01,mar03 .5,.4
r12	python run.py ref rest 90210 slr00,thr00,bir02,mar04 .5,.4
r13	python run.py ref rest 90210 slr01,thr01,bir03,mar05 .5,.4
r14	python run.py ref rest 90210 slr02,thr02,bir04,mar06 .5,.4
r15	python run.py ref rest 90210 slr03,thr03,bir05,mar07 .5,.4
r16	python run.py ref rest 90210 slr04,thr04,ror00,mar08 .5,.4
r17	python run.py ref rest 90210 slr05,thr05,ror01,mar09 .5,.4
r18	python run.py ref rest 90210 slr06,thr06,ror02 .5,.4
r19	python run.py ref rest 90210 slr07,thr07,ror03 .5,.4
p9	python t3.py edge 512 24 .6:4:.1:8,.5:4:.05:4,.4:5:.03:3
k4	python ctl4.py .03,.01,.003,.001 .5,.4
k5	python ctl5.py
sedm00	python t4.py edm00 1 14 .5:4:.05:4:1,.4:5:.03:3:1,.5:4:.01:4:1,.5:4:.05:2:1,.5:6:.05:4:1,.5:4:.05:4:7,.35:6:.01:2.5:3
sedm01	python t4.py edm01 1 14 .5:4:.05:4:1,.4:5:.03:3:1,.5:4:.01:4:1,.5:4:.05:2:1,.5:6:.05:4:1,.5:4:.05:4:7,.35:6:.01:2.5:3
sclm01	python t4.py clm01 1 14 .5:4:.05:4:1,.4:5:.03:3:1,.5:4:.01:4:1,.5:4:.05:2:1,.5:6:.05:4:1,.5:4:.05:4:7,.35:6:.01:2.5:3
sbim01	python t4.py bim01 1 14 .5:4:.05:4:1,.4:5:.03:3:1,.5:4:.01:4:1,.5:4:.05:2:1,.5:6:.05:4:1,.5:4:.05:4:7,.35:6:.01:2.5:3
