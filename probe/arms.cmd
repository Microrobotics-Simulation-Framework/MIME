t0	mkdir -p out && python run.py out/r.jsonl n=12,turns=.5,mode=held n=24,turns=.2,mode=drv,V=.15,nu=0 && python uni.py out/u.jsonl c=1,b=.007
