r10atm-4-p1	bash -c 'for d in .1 .05 .025 .0125; do for h in way end; do python flow.py scene=push dt=$d held=$h; done; done'
r10atm-4-p2	bash -c 'for d in .05 .025; do for h in way end; do python flow.py scene=push dt=$d held=$h rho=1000; done; done'
r10atm-4-p3	bash -c 'for d in .05 .025; do for h in way end; do python flow.py scene=push dt=$d held=$h rule=end; done; done'
r10atm-4-t	bash -c 'for d in .1 .05 .025; do python flow.py scene=turn gap=2e-4 T=.4 dt=$d first=1; done; python flow.py scene=turn gap=2e-4 T=.4 dt=.00625'
