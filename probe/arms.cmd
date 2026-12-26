g-tall-8	python nx.py kind=tall n=8 gap=0.25 modes=full,full-phi grads=1 qd=3
g-tall-12	python nx.py kind=tall n=12 gap=0.25 modes=full,full-phi grads=1 qd=3
g-tall-16	python nx.py kind=tall n=16 gap=0.25 modes=full,full-phi grads=1 qd=3
g-tall-24	python nx.py kind=tall n=24 gap=0.25 modes=full,full-phi grads=1 qd=3
g-one-6-full	python nx.py kind=one n=6 gap=1 modes=full grads=1 qd=3 pt=4 nph=1.0
g-one-6-full-phi	python nx.py kind=one n=6 gap=1 modes=full-phi grads=1 qd=3 pt=4 nph=1.0
g-one-8-full	python nx.py kind=one n=8 gap=1 modes=full grads=1 qd=3 pt=4 nph=1.0
g-one-8-full-phi	python nx.py kind=one n=8 gap=1 modes=full-phi grads=1 qd=3 pt=4 nph=1.0
g-one-12-full	python nx.py kind=one n=12 gap=1 modes=full grads=1 qd=3 pt=4 nph=1.0
g-one-12-full-phi	python nx.py kind=one n=12 gap=1 modes=full-phi grads=1 qd=3 pt=4 nph=1.0
g-one-16-full	python nx.py kind=one n=16 gap=1 modes=full grads=1 qd=3 pt=4 nph=1.0
g-one-16-full-phi	python nx.py kind=one n=16 gap=1 modes=full-phi grads=1 qd=3 pt=4 nph=1.0
g-curv-8	python nx.py kind=curv n=8 gap=0.1,1.0 modes=full,full-phi grads=1 qd=3 && python nx.py kind=curv n=8 gap=0.1 k=1 pt=4 modes=full,full-phi grads=1 qd=3 && python nx.py kind=tilt n=8 gap=0.1 modes=full,full-phi grads=1 qd=3
g-curv-16	python nx.py kind=curv n=16 gap=0.1,1.0 modes=full,full-phi grads=1 qd=3 && python nx.py kind=curv n=16 gap=0.1 k=1 pt=4 modes=full,full-phi grads=1 qd=3 && python nx.py kind=tilt n=16 gap=0.1 modes=full,full-phi grads=1 qd=3
r1-8-16-r	python nx.py kind=ring1 n=8 gap=1 rb=0.16 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=ring1 n=8 gap=1 rb=0.16 modes=gth p=3 pt=5 nph=1.0
r1-8-16-s	python nx.py kind=one n=8 gap=1 rb=0.16 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=one n=8 gap=1 rb=0.16 modes=gth p=3 pt=5 nph=1.0
r1-8-33-r	python nx.py kind=ring1 n=8 gap=1 rb=0.33 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=ring1 n=8 gap=1 rb=0.33 modes=gth p=3 pt=5 nph=1.0
r1-8-33-s	python nx.py kind=one n=8 gap=1 rb=0.33 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=one n=8 gap=1 rb=0.33 modes=gth p=3 pt=5 nph=1.0
r2-8-10	python nx.py kind=ring2 n=8 gap=1.0 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
r2-8-1	python nx.py kind=ring2 n=8 gap=0.1 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
r1-12-16-r	python nx.py kind=ring1 n=12 gap=1 rb=0.16 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=ring1 n=12 gap=1 rb=0.16 modes=gth p=3 pt=5 nph=1.0
r1-12-16-s	python nx.py kind=one n=12 gap=1 rb=0.16 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=one n=12 gap=1 rb=0.16 modes=gth p=3 pt=5 nph=1.0
r1-12-33-r	python nx.py kind=ring1 n=12 gap=1 rb=0.33 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=ring1 n=12 gap=1 rb=0.33 modes=gth p=3 pt=5 nph=1.0
r1-12-33-s	python nx.py kind=one n=12 gap=1 rb=0.33 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=one n=12 gap=1 rb=0.33 modes=gth p=3 pt=5 nph=1.0
r2-12-10	python nx.py kind=ring2 n=12 gap=1.0 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
r2-12-1	python nx.py kind=ring2 n=12 gap=0.1 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
r1-16-16-r	python nx.py kind=ring1 n=16 gap=1 rb=0.16 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=ring1 n=16 gap=1 rb=0.16 modes=gth p=3 pt=5 nph=1.0
r1-16-16-s	python nx.py kind=one n=16 gap=1 rb=0.16 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=one n=16 gap=1 rb=0.16 modes=gth p=3 pt=5 nph=1.0
r1-16-33-r	python nx.py kind=ring1 n=16 gap=1 rb=0.33 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=ring1 n=16 gap=1 rb=0.33 modes=gth p=3 pt=5 nph=1.0
r1-16-33-s	python nx.py kind=one n=16 gap=1 rb=0.33 modes=full,full-phi,gth pt=4 nph=1.0 && python nx.py kind=one n=16 gap=1 rb=0.33 modes=gth p=3 pt=5 nph=1.0
r2-16-10	python nx.py kind=ring2 n=16 gap=1.0 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
r2-16-1	python nx.py kind=ring2 n=16 gap=0.1 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
r2p3-8	python nx.py kind=ring2 n=8 gap=1.0,0.1 modes=full-phi,blend,cell,zone,sad p=3 pt=5 nph=1.0
r2p3-12	python nx.py kind=ring2 n=12 gap=1.0,0.1 modes=full-phi,blend,cell,zone,sad p=3 pt=5 nph=1.0
gap-0	python nx.py kind=ring2 n=12 rb=0.12 gap=1.2,1.44,1.68 modes=blend,full-phi p=3 pt=5 nph=1.0 solve=0
gap-3	python nx.py kind=ring2 n=12 rb=0.12 gap=1.92,2.16,2.4 modes=blend,full-phi p=3 pt=5 nph=1.0 solve=0
gap-6	python nx.py kind=ring2 n=12 rb=0.12 gap=2.64,2.88,3.12 modes=blend,full-phi p=3 pt=5 nph=1.0 solve=0
gap-9	python nx.py kind=ring2 n=12 rb=0.12 gap=3.36,3.6 modes=blend,full-phi p=3 pt=5 nph=1.0 solve=0
sh-0	python nx.py kind=ring2 n=8 gap=0.5 sx=0.0 modes=full-phi,blend,cell pt=4 nph=1.0 && python nx.py kind=ring2 n=8 gap=0.5 sx=0.125 modes=full-phi,blend,cell pt=4 nph=1.0
sh-2	python nx.py kind=ring2 n=8 gap=0.5 sx=0.25 modes=full-phi,blend,cell pt=4 nph=1.0 && python nx.py kind=ring2 n=8 gap=0.5 sx=0.375 modes=full-phi,blend,cell pt=4 nph=1.0
sh-4	python nx.py kind=ring2 n=8 gap=0.5 sx=0.5 modes=full-phi,blend,cell pt=4 nph=1.0 && python nx.py kind=ring2 n=8 gap=0.5 sx=0.625 modes=full-phi,blend,cell pt=4 nph=1.0
sh-6	python nx.py kind=ring2 n=8 gap=0.5 sx=0.75 modes=full-phi,blend,cell pt=4 nph=1.0 && python nx.py kind=ring2 n=8 gap=0.5 sx=0.875 modes=full-phi,blend,cell pt=4 nph=1.0
ctl-pt	python nx.py kind=ring2 n=8 gap=1.0 modes=full-phi,blend pt=5 nph=1.0 solve=0 && python nx.py kind=ring2 n=8 gap=1.0 modes=full-phi,blend pt=4 m=11 nph=1.0 solve=0 && python nx.py kind=one n=8 gap=1 modes=full-phi,rad pt=5 m=11 nph=1.0 solve=0
