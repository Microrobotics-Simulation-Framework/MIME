ksa	UNI_NQ=8 timeout 7000 python soft4.py out.json case=blocksoft
kta	UNI_NQ=8 timeout 7000 python soft4.py out.json case=blockstiff
bsa	UNI_NQ=8 timeout 7000 python soft4.py out.json case=barsoft
bta	UNI_NQ=8 timeout 7000 python soft4.py out.json case=barstiff
ks1	UNI_NQ=8 timeout 7000 python soft4.py out.json case=blocksoft share=1
bt1	UNI_NQ=8 timeout 7000 python soft4.py out.json case=barstiff share=1
ksf	UNI_NQ=8 timeout 7000 python soft4.py out.json case=blocksoft dt=.025
btf	UNI_NQ=8 timeout 7000 python soft4.py out.json case=barstiff dt=.025
ksh	UNI_NQ=8 timeout 7000 python soft4.py out.json case=blocksoft h=.5 ns=.1
bsh	UNI_NQ=8 timeout 7000 python soft4.py out.json case=barsoft h=.5 ns=.1
