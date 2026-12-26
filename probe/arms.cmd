apside	python -W ignore t1.py P side 1
apcorner	python -W ignore t1.py P corner 1
apdisc	python -W ignore t1.py P disc 1
apsplit	python -W ignore t1.py P split 1
apalong	python -W ignore t1.py P along 1
apshift	python -W ignore t1.py P shift 1
hpside	python -W ignore t1.py P side .5 1e4 64
hpcorner	python -W ignore t1.py P corner .5 1e4 64
hpalong	python -W ignore t1.py P along .5 1e4 64
hpshift	python -W ignore t1.py P shift .5 1e4 64
rp	python -W ignore t1.py P corner 1 0
gp	python -W ignore t1.py P gap 1 && python -W ignore t1.py P touch 1
cp	python -W ignore t1.py P carried 1 1e4 16
fplevel	python -W ignore t2.py P level 1 .3,.1,.03,.01,.003,.001 && python -W ignore t2.py P level 1 .1,.001 more
fpdisc	python -W ignore t2.py P disc 1 .3,.1,.03,.01,.003,.001 && python -W ignore t2.py P disc 1 .1,.001 more
fptilt	python -W ignore t2.py P tilt 1 .3,.1,.03,.01,.003,.001 && python -W ignore t2.py P tilt 1 .1,.001 more
azside	python -W ignore t1.py Z side 1
azcorner	python -W ignore t1.py Z corner 1
azdisc	python -W ignore t1.py Z disc 1
azsplit	python -W ignore t1.py Z split 1
azalong	python -W ignore t1.py Z along 1
azshift	python -W ignore t1.py Z shift 1
hzside	python -W ignore t1.py Z side .5 1e4 64
hzcorner	python -W ignore t1.py Z corner .5 1e4 64
hzalong	python -W ignore t1.py Z along .5 1e4 64
hzshift	python -W ignore t1.py Z shift .5 1e4 64
rz	python -W ignore t1.py Z corner 1 0
gz	python -W ignore t1.py Z gap 1 && python -W ignore t1.py Z touch 1
cz	python -W ignore t1.py Z carried 1 1e4 16
fzlevel	python -W ignore t2.py Z level 1 .3,.1,.03,.01,.003,.001 && python -W ignore t2.py Z level 1 .1,.001 more
fzdisc	python -W ignore t2.py Z disc 1 .3,.1,.03,.01,.003,.001 && python -W ignore t2.py Z disc 1 .1,.001 more
fztilt	python -W ignore t2.py Z tilt 1 .3,.1,.03,.01,.003,.001 && python -W ignore t2.py Z tilt 1 .1,.001 more
nlevel	python -W ignore t2.py Pn level 1 .3,.1,.03,.01,.003,.001
ndisc	python -W ignore t2.py Pn disc 1 .3,.1,.03,.01,.003,.001
ntilt	python -W ignore t2.py Pn tilt 1 .3,.1,.03,.01,.003,.001
q0	for h in 1 .5 .3; do python -W ignore t4.py level .1 $h 0; python -W ignore t4.py level .001 $h 0; python -W ignore t4.py disc 2 $h 0; done
q1	for h in 1 .5 .3; do python -W ignore t4.py level .1 $h 1; python -W ignore t4.py level .001 $h 1; python -W ignore t4.py disc 2 $h 1; done
