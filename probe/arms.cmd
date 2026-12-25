zc_0	/usr/bin/time -v python run.py zpot rest open film-disc,film-box,slot,edge 2,1,.5
zc_4	/usr/bin/time -v python run.py zpot rest open fins,sealed,closing,birth 2,1,.5
zc_8	/usr/bin/time -v python run.py zpot rest open long,rotor,posts,hole 2,1,.5
zc_12	/usr/bin/time -v python run.py zpot rest open open,fall,channel,slot-turned 2,1,.5
zc_16	/usr/bin/time -v python run.py zpot rest open rotor-turned 2,1,.5
zf_0	/usr/bin/time -v python run.py zpot rest open film-disc,film-box,slot,edge .25
zf_4	/usr/bin/time -v python run.py zpot rest open fins,sealed,closing,birth .25
zf_8	/usr/bin/time -v python run.py zpot rest open long,rotor,posts,hole .25
zf_12	/usr/bin/time -v python run.py zpot rest open open,fall,channel,slot-turned .25
zf_16	/usr/bin/time -v python run.py zpot rest open rotor-turned .25
m0	python moves.py film-box,edge,closing,birth 1
m4	python moves.py long,rotor,posts,hole 1
m8	python moves.py open,fall,rotor-turned 1
