s-tilt-4	python nx.py kind=tilt n=4 gap=1.0,0.1,0.01 modes=full,full-phi,V,N,V-nophi grads=1 && python nx.py kind=tilt n=4 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-tilt-8	python nx.py kind=tilt n=8 gap=1.0,0.1,0.01 modes=full,full-phi,V,N,V-nophi grads=1 && python nx.py kind=tilt n=8 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-tilt-12	python nx.py kind=tilt n=12 gap=1.0,0.1,0.01 modes=full,full-phi,V,N grads=1 && python nx.py kind=tilt n=12 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-tilt-16	python nx.py kind=tilt n=16 gap=1.0,0.1,0.01 modes=full,full-phi,V,N grads=1 && python nx.py kind=tilt n=16 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-tilt-24	python nx.py kind=tilt n=24 gap=1.0,0.1,0.01 modes=full,full-phi,V,N grads=1 && python nx.py kind=tilt n=24 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-curv-4	python nx.py kind=curv n=4 gap=1.0,0.1,0.01 modes=full,full-phi,V,V-nophi grads=1 && python nx.py kind=curv n=4 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-curv-8	python nx.py kind=curv n=8 gap=1.0,0.1,0.01 modes=full,full-phi,V,V-nophi grads=1 && python nx.py kind=curv n=8 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-curv-12	python nx.py kind=curv n=12 gap=1.0,0.1,0.01 modes=full,full-phi,V grads=1 && python nx.py kind=curv n=12 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-curv-16	python nx.py kind=curv n=16 gap=1.0,0.1,0.01 modes=full,full-phi,V grads=1 && python nx.py kind=curv n=16 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-curv-24	python nx.py kind=curv n=24 gap=1.0,0.1,0.01 modes=full,full-phi,V grads=1 && python nx.py kind=curv n=24 gap=1.0,0.1,0.01 modes=V p=3 pt=6
s-tall-8	python nx.py kind=tall n=8 gap=0.25 modes=full,full-phi,V,N grads=1 && python nx.py kind=tall n=8 gap=0.25 modes=V p=3 pt=6
s-tall-12	python nx.py kind=tall n=12 gap=0.25 modes=full,full-phi,V,N grads=1 && python nx.py kind=tall n=12 gap=0.25 modes=V p=3 pt=6
s-tall-16	python nx.py kind=tall n=16 gap=0.25 modes=full,full-phi,V,N grads=1 && python nx.py kind=tall n=16 gap=0.25 modes=V p=3 pt=6
s-tall-24	python nx.py kind=tall n=24 gap=0.25 modes=full,full-phi,V,N grads=1 && python nx.py kind=tall n=24 gap=0.25 modes=V p=3 pt=6
k-tilt-4	python nx.py kind=tilt n=4 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4 grads=1
k-tilt-8	python nx.py kind=tilt n=8 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4 grads=1
k-tilt-12	python nx.py kind=tilt n=12 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4 grads=1
k-tilt-16	python nx.py kind=tilt n=16 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4
k-curv-4	python nx.py kind=curv n=4 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4 grads=1
k-curv-8	python nx.py kind=curv n=8 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4 grads=1
k-curv-12	python nx.py kind=curv n=12 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4 grads=1
k-curv-16	python nx.py kind=curv n=16 gap=1.0,0.1,0.01 k=1 modes=full,full-phi,V pt=4
one-6	python nx.py kind=one n=6 gap=1 modes=full,full-phi,rad pt=4 nph=1.0 && python nx.py kind=one n=6 gap=1 modes=rad p=3 pt=5 nph=1.0
one-8	python nx.py kind=one n=8 gap=1 modes=full,full-phi,rad pt=4 nph=1.0 && python nx.py kind=one n=8 gap=1 modes=rad p=3 pt=5 nph=1.0
one-12	python nx.py kind=one n=12 gap=1 modes=full,full-phi,rad pt=4 nph=1.0 && python nx.py kind=one n=12 gap=1 modes=rad p=3 pt=5 nph=1.0
one-16	python nx.py kind=one n=16 gap=1 modes=full,full-phi,rad pt=4 nph=1.0 && python nx.py kind=one n=16 gap=1 modes=rad p=3 pt=5 nph=1.0
two-8-10	python nx.py kind=two n=8 gap=1.0 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
two-8-01	python nx.py kind=two n=8 gap=0.1 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
two-12-10	python nx.py kind=two n=12 gap=1.0 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
two-12-01	python nx.py kind=two n=12 gap=0.1 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
two-16-10	python nx.py kind=two n=16 gap=1.0 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
two-16-01	python nx.py kind=two n=16 gap=0.1 modes=full,full-phi,blend,cell,zone,sad pt=4 nph=1.0
