c0	for t in box-x box-y disc-x; do python truth9.py sweep-$t FLAGSHIP old=1 q=0,.125,.25,.375,.5,.625,.75,.875,.984375; done
c1	for t in box-t disc-y; do python truth9.py sweep-$t FLAGSHIP old=1 q=0,.125,.25,.375,.5,.625,.75,.875,.984375; done
c2	for t in box-x box-y; do python truth9.py sweep-$t HARD old=1 q=0,.125,.25,.375,.5,.625,.75,.875,.984375; done
c3	for t in box-t disc-x disc-y; do python truth9.py sweep-$t HARD old=1 q=0,.125,.25,.375,.5,.625,.75,.875,.984375; done
