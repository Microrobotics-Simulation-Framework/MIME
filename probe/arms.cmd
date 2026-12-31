r10atm-f-t1	bash -c 'for d in .1 .05 .025; do python flow.py scene=turn gap=1e-3 T=.4 dt=$d rule=half; python flow.py scene=turn gap=1e-3 T=.4 dt=$d rule=end; done'
r10atm-f-t2	bash -c 'for d in .0125 .00625; do python flow.py scene=turn gap=1e-3 T=.4 dt=$d rule=half; done'
r10atm-f-t3	bash -c 'for d in .05 .025 .0125; do python flow.py scene=turn gap=1e-3 T=.4 dt=$d rho=1000 rule=half; done'
r10atm-f-t4	bash -c 'for d in .05 .025 .0125; do python flow.py scene=turn gap=2e-4 T=.4 dt=$d rule=half; done'
r10atm-f-o1	bash -c 'for d in .1 .05 .025; do python flow.py scene=obl T=.8 dt=$d rule=half; done'
r10atm-f-o2	python flow.py scene=obl T=.8 dt=.0125 rule=half
r10atm-f-o3	bash -c 'for d in .05 .025; do python flow.py scene=obl T=.8 dt=$d rule=end; python flow.py scene=obl T=.8 dt=$d rule=noT; done'
r10atm-f-o4	bash -c 'for d in .05 .025; do python flow.py scene=obl T=.8 rho=1000 dt=$d rule=half v=1; done'
r10atm-f-o5	python flow.py scene=obl T=.8 rho=1000 dt=.0125 rule=half
r10atm-f-o6	bash -c 'for d in .05 .025; do python flow.py scene=obl T=.8 rho=1000 dt=$d rule=half first=1; done'
r10atm-f-w1	bash -c 'for r in 100 1000; do for d in .05 .025 .0125; do python flow.py scene=settle gap=.05 T=.6 rho=$r dt=$d rule=half; done; done'
r10atm-f-w2	bash -c 'for r in 100 1000; do for d in .05 .025; do python flow.py scene=settle gap=.05 T=.6 rho=$r dt=$d rule=end; python flow.py scene=roll gap=.01 T=.6 rho=$r dt=$d rule=half; done; done'
