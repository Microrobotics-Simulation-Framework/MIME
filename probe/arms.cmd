r10atm-5-p1	bash -c 'for d in .1 .05 .025 .0125; do for h in way end; do python flow.py scene=push dt=$d held=$h; done; done'
r10atm-5-p2	bash -c 'for d in .05 .025; do for h in way end; do python flow.py scene=push dt=$d held=$h rho=1000; done; done'
r10atm-5-p3	bash -c 'for d in .05 .025; do for h in way end; do python flow.py scene=push dt=$d held=$h rule=end; done; done'
