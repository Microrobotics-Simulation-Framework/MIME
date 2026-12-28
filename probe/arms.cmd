r6sca-mo0	timeout 18000 python scn.py straight-dense-b out nl=4,1 org=-.17,-.43,-.71 tag=_o0 || true
r6sca-mo1	timeout 18000 python scn.py straight-dense-b out nl=4,1 org=-.5,-.5,-.5 tag=_o1 || true
r6sca-mo2	timeout 18000 python scn.py straight-dense-b out nl=4,1 org=-.83,-.29,-.11 tag=_o2 || true
r6sca-mos	timeout 18000 python scn.py slant-dense-b out nl=4,1 org=-.17,-.43,-.71 tag=_o0 || true
r6sca-mpts	timeout 18000 python scn.py straight-dense-b out nl=4,1 n=9 steps=20 tag=_pts || true
r6sca-mbsdb	timeout 18000 python scn.py ballspin-dense-b out nl=4,1 || true
