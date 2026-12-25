f0	/usr/bin/time -v python run.py zpot rest open film-box .3
f1	/usr/bin/time -v python run.py zpot rest open fins .3
f2	/usr/bin/time -v python run.py zpot rest open long .3
f3	/usr/bin/time -v python run.py zpot rest open film-disc,film-box,slot,edge,fins,sealed,closing,birth,long,rotor,posts,hole,open,fall,slot-turned,rotor-turned 1
m	python moves.py film-box,fall,hole 1
