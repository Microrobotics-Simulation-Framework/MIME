r6mkl_r1ft	CODES=fem,tru python -W ignore run.py o.jsonl rest:.001
r6mkl_r1em	CODES=encl MODES=mkl,mkl1 python -W ignore run.py o.jsonl rest:.001
r6mkl_r1es	CODES=encl MODES=mkl,splu python -W ignore run.py o.jsonl rest:.001
