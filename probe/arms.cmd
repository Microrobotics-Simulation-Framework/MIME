r6b_level_2long	python -W ignore dense.py acc o.jsonl key=level:.75,level:1,level:1.3,level:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6 && python -W ignore dense.py acc o.jsonl key=level:.1,level:.01 h=1,.5,.25 a=0 p=2 fac=long lat=3
r6b_level_2cut	python -W ignore dense.py acc o.jsonl key=level:.75,level:1,level:1.3,level:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3 && python -W ignore dense.py acc o.jsonl key=level:.1,level:.01 h=1,.5,.25 a=0 p=2 fac=cut lat=3
r6b_level_3long	python -W ignore dense.py acc o.jsonl key=level:.75,level:1,level:1.3,level:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3 && python -W ignore dense.py acc o.jsonl key=level:.1,level:.01 h=1,.5,.25 a=0 p=3 fac=long lat=3
r6b_turn_2long	python -W ignore dense.py acc o.jsonl key=turn:.75,turn:1,turn:1.3,turn:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6 && python -W ignore dense.py acc o.jsonl key=turn:.1,turn:.01 h=1,.5,.25 a=0 p=2 fac=long lat=3
r6b_turn_2cut	python -W ignore dense.py acc o.jsonl key=turn:.75,turn:1,turn:1.3,turn:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3 && python -W ignore dense.py acc o.jsonl key=turn:.1,turn:.01 h=1,.5,.25 a=0 p=2 fac=cut lat=3
r6b_turn_3long	python -W ignore dense.py acc o.jsonl key=turn:.75,turn:1,turn:1.3,turn:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3 && python -W ignore dense.py acc o.jsonl key=turn:.1,turn:.01 h=1,.5,.25 a=0 p=3 fac=long lat=3
r6b_round_2long	python -W ignore dense.py acc o.jsonl key=round:.75,round:1,round:1.3,round:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6 && python -W ignore dense.py acc o.jsonl key=round:.1,round:.01 h=1,.5,.25 a=0 p=2 fac=long lat=3
r6b_round_2cut	python -W ignore dense.py acc o.jsonl key=round:.75,round:1,round:1.3,round:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3 && python -W ignore dense.py acc o.jsonl key=round:.1,round:.01 h=1,.5,.25 a=0 p=2 fac=cut lat=3
r6b_round_3long	python -W ignore dense.py acc o.jsonl key=round:.75,round:1,round:1.3,round:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3 && python -W ignore dense.py acc o.jsonl key=round:.1,round:.01 h=1,.5,.25 a=0 p=3 fac=long lat=3
r6b_disc_2long	python -W ignore dense.py acc o.jsonl key=disc:.75,disc:1,disc:1.3,disc:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6 && python -W ignore dense.py acc o.jsonl key=disc:.1 h=1,.5,.25 a=0 p=2 fac=long lat=3
r6b_disc_2cut	python -W ignore dense.py acc o.jsonl key=disc:.75,disc:1,disc:1.3,disc:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3 && python -W ignore dense.py acc o.jsonl key=disc:.1 h=1,.5,.25 a=0 p=2 fac=cut lat=3
r6b_disc_3long	python -W ignore dense.py acc o.jsonl key=disc:.75,disc:1,disc:1.3,disc:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3 && python -W ignore dense.py acc o.jsonl key=disc:.1 h=1,.5,.25 a=0 p=3 fac=long lat=3
r6b_plate_2long	python -W ignore dense.py acc o.jsonl key=plate:.75,plate:1,plate:1.3,plate:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6 && python -W ignore dense.py acc o.jsonl key=plate:.1,plate:.01 h=1,.5,.25 a=0 p=2 fac=long lat=3
r6b_plate_2cut	python -W ignore dense.py acc o.jsonl key=plate:.75,plate:1,plate:1.3,plate:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3 && python -W ignore dense.py acc o.jsonl key=plate:.1,plate:.01 h=1,.5,.25 a=0 p=2 fac=cut lat=3
r6b_plate_3long	python -W ignore dense.py acc o.jsonl key=plate:.75,plate:1,plate:1.3,plate:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3 && python -W ignore dense.py acc o.jsonl key=plate:.1,plate:.01 h=1,.5,.25 a=0 p=3 fac=long lat=3
r6b_corner3_2long	python -W ignore dense.py acc o.jsonl key=corner3:.75,corner3:1,corner3:1.3,corner3:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6
r6b_corner3_2cut	python -W ignore dense.py acc o.jsonl key=corner3:.75,corner3:1,corner3:1.3,corner3:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3
r6b_corner3_3long	python -W ignore dense.py acc o.jsonl key=corner3:.75,corner3:1,corner3:1.3,corner3:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3
r6b_nest_2long	python -W ignore dense.py acc o.jsonl key=nest:.75,nest:1,nest:1.3,nest:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6
r6b_nest_2cut	python -W ignore dense.py acc o.jsonl key=nest:.75,nest:1,nest:1.3,nest:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3
r6b_nest_3long	python -W ignore dense.py acc o.jsonl key=nest:.75,nest:1,nest:1.3,nest:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3
r6b_two_2long	python -W ignore dense.py acc o.jsonl key=two:.75,two:1,two:1.3,two:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=long lat=6
r6b_two_2cut	python -W ignore dense.py acc o.jsonl key=two:.75,two:1,two:1.3,two:2 h=1,.5,.25 a=0,100,1e4 p=2 fac=cut lat=3
r6b_two_3long	python -W ignore dense.py acc o.jsonl key=two:.75,two:1,two:1.3,two:2 h=1,.5,.25 a=0,100,1e4 p=3 fac=long lat=3
