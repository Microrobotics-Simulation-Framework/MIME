ktX	UNI_NQ=8 timeout 15000 python soft4.py out.json case=blockstiff
bsX	UNI_NQ=8 timeout 15000 python soft4.py out.json case=barsoft
stX	UNI_NQ=8 timeout 15000 python soft5.py out.json case=stf_995219
stF	UNI_NQ=8 timeout 15000 python soft5.py out.json case=stf_995219 dt=.05 share=M.75,B.25
trX	UNI_NQ=8 timeout 15000 python soft5.py out.json case=trn_995219
trF	UNI_NQ=8 timeout 15000 python soft5.py out.json case=trn_995219 dt=.05 share=M.75,B.25
