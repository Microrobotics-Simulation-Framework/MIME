a0	for t in box-x box-y box-t disc-x disc-y box-floor; do python truth9.py sweep-$t REST q=0,.25,.5,.75,.984375; done; python truth9.py sweep-box-turn REST q=0,.4,.785398163397448,1.2,1.546253
a1	for t in box-x box-y box-t disc-x disc-y box-floor; do python truth9.py sweep-$t FLAGSHIP q=0,.25,.5,.75,.984375; done; python truth9.py sweep-box-turn FLAGSHIP q=0,.4,.785398163397448,1.2,1.546253
a2	for t in box-x box-y box-t disc-x disc-y box-floor; do python truth9.py sweep-$t HARD q=0,.25,.5,.75,.984375; done
a3	for t in box-x box-y box-t disc-x disc-y; do python truth9.py sweep-$t FLAGSHIP old=1 q=0,.125,.25,.375,.5,.625,.75,.875,.984375; done
a4	for t in box-x box-y box-t disc-x disc-y; do python truth9.py sweep-$t HARD old=1 q=0,.125,.25,.375,.5,.625,.75,.875,.984375; done
a5	python truth9.py pair REST; python truth9.py pair FLAGSHIP
a6	python truth9.py corner REST; python truth9.py corner FLAGSHIP
a7	python truth9.py strand REST; python truth9.py strand FLAGSHIP
