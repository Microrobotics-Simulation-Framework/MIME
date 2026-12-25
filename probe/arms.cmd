E0	python run.py codeaE rest 1591673979 fir00,fir04,fir08,slr00,slr04,slr08,edr00,edr04,thr00,thr04,thr08,clr02,clr06,bir02,ror00,ror04,por02,mar00,mar04,mar08 1
E1	python run.py codeaE rest 1591673979 fir01,fir05,fir09,slr01,slr05,slr09,edr01,edr05,thr01,thr05,thr09,clr03,clr07,bir03,ror01,ror05,por03,mar01,mar05,mar09 1
E2	python run.py codeaE rest 1591673979 fir02,fir06,fir10,slr02,slr06,slr10,edr02,edr06,thr02,thr06,clr00,clr04,bir00,bir04,ror02,por00,por04,mar02,mar06 1
E3	python run.py codeaE rest 1591673979 fir03,fir07,fir11,slr03,slr07,slr11,edr03,edr07,thr03,thr07,clr01,clr05,bir01,bir05,ror03,por01,por05,mar03,mar07 1
S1	python tri.py 1591673979 ror02 1,0.5,0.25 > tri.jsonl
S2	python tri.py 1591673979 fir02,fir10,slr06,edr02,thr02,clr00,bir00,ror02 1,0.5,0.25 > tri.jsonl
S3	python run.py codep rest 1591673979 thr02,clr00,bir00,ror02 1,0.5,0.25
