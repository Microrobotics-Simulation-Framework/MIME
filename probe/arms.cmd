barstiffX	UNI_NQ=8 timeout 9000 python soft4.py out.json case=barstiff dt=.1 share=B.05,M.45,M.45,B.05
barstiffY	UNI_NQ=8 timeout 9000 python soft4.py out.json case=barstiff dt=.075 share=B.1,M.8,B.1
blocksoftX	UNI_NQ=8 timeout 9000 python soft4.py out.json case=blocksoft dt=.1 share=B.05,M.45,M.45,B.05
blocksoftY	UNI_NQ=8 timeout 9000 python soft4.py out.json case=blocksoft dt=.075 share=B.1,M.8,B.1
pushr	UNI_NQ=8 python runs.py o_X.json case=push half=.75,.5 th=.3 rb=2 load=266.6666667,80 torque=100 rho=100 T=.6 tol=1e-4 its=5 body=rigid dt=.1 share=B.05,M.45,M.45,B.05 && UNI_NQ=8 python runs.py o_Y.json case=push half=.75,.5 th=.3 rb=2 load=266.6666667,80 torque=100 rho=100 T=.6 tol=1e-4 its=5 body=rigid dt=.075 share=B.1,M.8,B.1
pushX	UNI_NQ=8 python runs.py o_X.json case=push half=.75,.5 th=.3 rb=2 load=266.6666667,80 torque=100 rho=100 T=.6 tol=1e-4 its=5 m=1000 dt=.1 share=B.05,M.45,M.45,B.05
pushY	UNI_NQ=8 python runs.py o_Y.json case=push half=.75,.5 th=.3 rb=2 load=266.6666667,80 torque=100 rho=100 T=.6 tol=1e-4 its=5 m=1000 dt=.075 share=B.1,M.8,B.1
