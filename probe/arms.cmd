r5brw-one-a-c	python one.py a,on,b 1,.5,.25 0,100,10000 f,m,s1.5,s1.37,s1,s2
r5brw-one-wa-c	python one.py wa,won,wb 1,.5,.25 0,100,10000 f,m,s1.5,s1.37,s1,s2
r5brw-one-ta-c	python one.py ta,tb 1,.5,.25 0,100,10000 f,m,s1.5,s1.37,s1,s2
r5brw-one-da-c	python one.py da,db,don 1,.5,.25 0,100,10000 f,m,s1.5,s1.37,s1,s2
r5brw-one-a-f	python one.py a,on .125 0,10000 m,s1.5
r5brw-one-b-f	python one.py b,wa .125 0,10000 m,s1.5
r5brw-one-won-f	python one.py won,wb .125 0,10000 m,s1.5
r5brw-one-ta-f	python one.py ta,tb .125 0,10000 m,s1.5
r5brw-one-da-f	python one.py da,db .125 0,10000 m,s1.5
r5brw-one-don-f	python one.py don .125 0,10000 m,s1.5
r5brw-two-pa	python one.py pa,pb,pon 1,.5,.25 0,10000 m,s1.5,s1.37
r5brw-two-pa-f	python one.py pa,pb,pon .125 0,10000 m,s1.5
r5brw-two-qa	python one.py qa,qb 1,.5,.25 0,10000 m,s1.5,s1.37
r5brw-two-qa-f	python one.py qa,qb .125 0,10000 m,s1.5
r5brw-two-n005	python one.py n0.05,n0.3 1,.5,.25 0,10000 m,s1.5,s1.37
r5brw-two-n005-f	python one.py n0.05,n0.3 .125 0,10000 m,s1.5
r5brw-two-n07	python one.py n0.7,n1.2 1,.5,.25 0,10000 m,s1.5,s1.37
r5brw-two-n07-f	python one.py n0.7,n1.2 .125 0,10000 m,s1.5
r5brw-film-level	python tab.py level 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py level 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5 && python tab.py level .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py level .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5
r5brw-film-tilt	python tab.py tilt 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py tilt 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5 && python tab.py tilt .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py tilt .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5
r5brw-film-disc	python tab.py disc 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py disc 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5 && python tab.py disc .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py disc .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5
r5brw-film-plate	python tab.py plate 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py plate 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5 && python tab.py plate .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py plate .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5
r5brw-film-nook	python tab.py nook 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py nook 1 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5 && python tab.py nook .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=0 && python tab.py nook .5 .001,.01,.03,.1,.3,.5,.7,1,1.4 0 strip=1.5
r5brw-mv-m	python move.py m 1 && python move.py m 1 fine && python move.py m .5 && python move.py m .5 fine
r5brw-mv-s15	python move.py s1.5 1 && python move.py s1.5 1 fine && python move.py s1.5 .5 && python move.py s1.5 .5 fine
r5brw-mv-s137	python move.py s1.37 1 && python move.py s1.37 1 fine && python move.py s1.37 .5 && python move.py s1.37 .5 fine
r5brw-mv-s1	python move.py s1 1 && python move.py s1 1 fine && python move.py s1 .5 && python move.py s1 .5 fine
r5brw-m-box-ramp-c	python march.py box ramp 1 m && python march.py box ramp 1 s1.5 && python march.py box ramp 1 s1.37 && python march.py box ramp .5 m && python march.py box ramp .5 s1.5 && python march.py box ramp .5 s1.37
r5brw-m-box-ramp-25-m	python march.py box ramp .25 m
r5brw-m-box-ramp-25-s15	python march.py box ramp .25 s1.5
r5brw-m-box-ramp-125-m	python march.py box ramp .125 m
r5brw-m-box-ramp-125-s15	python march.py box ramp .125 s1.5
r5brw-m-box-const-c	python march.py box const 1 m && python march.py box const 1 s1.5 && python march.py box const 1 s1.37 && python march.py box const .5 m && python march.py box const .5 s1.5 && python march.py box const .5 s1.37
r5brw-m-box-const-25-m	python march.py box const .25 m
r5brw-m-box-const-25-s15	python march.py box const .25 s1.5
r5brw-m-box-const-125-m	python march.py box const .125 m
r5brw-m-box-const-125-s15	python march.py box const .125 s1.5
r5brw-m-disc-ramp-c	python march.py disc ramp 1 m && python march.py disc ramp 1 s1.5 && python march.py disc ramp 1 s1.37 && python march.py disc ramp .5 m && python march.py disc ramp .5 s1.5 && python march.py disc ramp .5 s1.37
r5brw-m-disc-ramp-25-m	python march.py disc ramp .25 m
r5brw-m-disc-ramp-25-s15	python march.py disc ramp .25 s1.5
r5brw-m-disc-ramp-125-m	python march.py disc ramp .125 m
r5brw-m-disc-ramp-125-s15	python march.py disc ramp .125 s1.5
r5brw-m-disc-const-c	python march.py disc const 1 m && python march.py disc const 1 s1.5 && python march.py disc const 1 s1.37 && python march.py disc const .5 m && python march.py disc const .5 s1.5 && python march.py disc const .5 s1.37
r5brw-m-disc-const-25-m	python march.py disc const .25 m
r5brw-m-disc-const-25-s15	python march.py disc const .25 s1.5
r5brw-m-disc-const-125-m	python march.py disc const .125 m
r5brw-m-disc-const-125-s15	python march.py disc const .125 s1.5
r5brw-m-turn-ramp-c	python march.py turn ramp 1 m && python march.py turn ramp 1 s1.5 && python march.py turn ramp 1 s1.37 && python march.py turn ramp .5 m && python march.py turn ramp .5 s1.5 && python march.py turn ramp .5 s1.37
r5brw-m-turn-ramp-25-m	python march.py turn ramp .25 m
r5brw-m-turn-ramp-25-s15	python march.py turn ramp .25 s1.5
r5brw-m-turn-const-c	python march.py turn const 1 m && python march.py turn const 1 s1.5 && python march.py turn const 1 s1.37 && python march.py turn const .5 m && python march.py turn const .5 s1.5 && python march.py turn const .5 s1.37
r5brw-m-turn-const-25-m	python march.py turn const .25 m
r5brw-m-turn-const-25-s15	python march.py turn const .25 s1.5
r5brw-mo-c	python march.py box ramp 1 m 32 1600 off && python march.py box ramp 1 s1.5 32 1600 off && python march.py box ramp .5 m 32 1600 off && python march.py box ramp .5 s1.5 32 1600 off && python march.py box ramp .25 m 32 1600 off && python march.py box ramp .25 s1.5 32 1600 off
