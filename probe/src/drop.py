import sys, numpy as np, rooms, mg
S=rooms.Room(**rooms.parse(sys.argv[1])); Lf=rooms.system(S)
M=mg.MG(S,Lf,null='drop',chains='chainV'); c=M.chinfo[0]
d=[q for q in c['dropped'] if q[2]==2]; print(c['left'],len(d)); 
for q in d: print(q)
