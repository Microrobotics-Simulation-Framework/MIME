r6sca-mrest	python go.py out/rest1.json room=ball:3,3,3:3 body=ball:1 c=3,3,3_3.6,3,3.8_4.14,3,4.52 org=0,0,0 k2=0,1,100,10000 nl=4,1
r6sca-mnud1	python nudgem.py straight-dense-c 5 out/nudge-straight-dense-c.json
r6sca-mnud2	python nudgem.py slant-dense-c 5 out/nudge-slant-dense-c.json
r6sca-mbcdc	timeout 18000 python scn.py ballcar-dense-c out nl=4,1 || true
r6sca-mbcmb	timeout 18000 python scn.py ballcar-mid-b out nl=4,1 || true
r6sca-mbsdc	timeout 18000 python scn.py ballspin-dense-c out nl=4,1 || true
