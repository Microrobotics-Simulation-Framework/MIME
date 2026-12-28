soft5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=soft
heavy5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=heavy
stiff5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=stiff
turn5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=turn
wallbar5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=wallbar
kick5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=kick
soft1	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=soft share=1
kick1	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=kick share=1
disc50	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=disc dt=.1 G=50 ns=.2
disc5	UNI_NQ=8 timeout 12600 python scf.py out/out.json case=disc dt=.1 G=5 ns=.2
