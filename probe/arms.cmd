wall0	python ws.py wall0 suite=wall 'i=[0, 10, 20, 30, 40, 50]'
wall1	python ws.py wall1 suite=wall 'i=[1, 11, 21, 31, 41, 51]'
wall2	python ws.py wall2 suite=wall 'i=[2, 12, 22, 32, 42, 52]'
wall3	python ws.py wall3 suite=wall 'i=[3, 13, 23, 33, 43, 53]'
wall4	python ws.py wall4 suite=wall 'i=[4, 14, 24, 34, 44, 54]'
wall5	python ws.py wall5 suite=wall 'i=[5, 15, 25, 35, 45, 55]'
wall6	python ws.py wall6 suite=wall 'i=[6, 16, 26, 36, 46, 56]'
wall7	python ws.py wall7 suite=wall 'i=[7, 17, 27, 37, 47, 57]'
wall8	python ws.py wall8 suite=wall 'i=[8, 18, 28, 38, 48, 58]'
wall9	python ws.py wall9 suite=wall 'i=[9, 19, 29, 39, 49, 59]'
thinA0	python ws.py thinA0 suite=thin 'i=[0, 10, 20, 30]' 'lat=(0,1)'
thinA1	python ws.py thinA1 suite=thin 'i=[1, 11, 21, 31]' 'lat=(0,1)'
thinA2	python ws.py thinA2 suite=thin 'i=[2, 12, 22, 32]' 'lat=(0,1)'
thinA3	python ws.py thinA3 suite=thin 'i=[3, 13, 23, 33]' 'lat=(0,1)'
thinA4	python ws.py thinA4 suite=thin 'i=[4, 14, 24, 34]' 'lat=(0,1)'
thinA5	python ws.py thinA5 suite=thin 'i=[5, 15, 25, 35]' 'lat=(0,1)'
thinA6	python ws.py thinA6 suite=thin 'i=[6, 16, 26, 36]' 'lat=(0,1)'
thinA7	python ws.py thinA7 suite=thin 'i=[7, 17, 27, 37]' 'lat=(0,1)'
thinA8	python ws.py thinA8 suite=thin 'i=[8, 18, 28, 38]' 'lat=(0,1)'
thinA9	python ws.py thinA9 suite=thin 'i=[9, 19, 29, 39]' 'lat=(0,1)'
thinQ	python ws.py thinQ suite=thin 'i=[0,1,2,3,4,5,6,7]' forms=SW 'lat=(0,1)' ng=4 nq=8
tipA0	python ws.py tipA0 suite=tip 'i=[0, 4, 8, 12, 16]' 'lat=(0,1)'
tipG0	python ws.py tipG0 suite=tip 'i=[0, 4, 8, 12, 16]' 'lat=(1,2,3)' forms=PW graded=1
tipA1	python ws.py tipA1 suite=tip 'i=[1, 5, 9, 13, 17]' 'lat=(0,1)'
tipG1	python ws.py tipG1 suite=tip 'i=[1, 5, 9, 13, 17]' 'lat=(1,2,3)' forms=PW graded=1
tipA2	python ws.py tipA2 suite=tip 'i=[2, 6, 10, 14, 18]' 'lat=(0,1)'
tipG2	python ws.py tipG2 suite=tip 'i=[2, 6, 10, 14, 18]' 'lat=(1,2,3)' forms=PW graded=1
tipA3	python ws.py tipA3 suite=tip 'i=[3, 7, 11, 15, 19]' 'lat=(0,1)'
tipG3	python ws.py tipG3 suite=tip 'i=[3, 7, 11, 15, 19]' 'lat=(1,2,3)' forms=PW graded=1
thickA0	python ws.py thickA0 suite=thick 'i=[0, 4, 8, 12, 16, 20, 24]' 'lat=(0,1)'
thickA1	python ws.py thickA1 suite=thick 'i=[1, 5, 9, 13, 17, 21, 25]' 'lat=(0,1)'
thickA2	python ws.py thickA2 suite=thick 'i=[2, 6, 10, 14, 18, 22, 26]' 'lat=(0,1)'
thickA3	python ws.py thickA3 suite=thick 'i=[3, 7, 11, 15, 19, 23, 27]' 'lat=(0,1)'
par	python ws.py par suite=par 'i=(0,1,2,3)' 'lat=(0,)'
parf	python ws.py parf suite=par 'i=(5,7)' 'lat=(0,)' face=1
hole	python ws.py hole suite=hole 'i=(1,2,3,4,5,6)' 'lat=(0,1)'
bal0	python ws.py bal0 suite=bal 'i=[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56]' 'lat=(0,1,2)' forms=S
bal1	python ws.py bal1 suite=bal 'i=[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57]' 'lat=(0,1,2)' forms=S
bal2	python ws.py bal2 suite=bal 'i=[2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58]' 'lat=(0,1,2)' forms=S
bal3	python ws.py bal3 suite=bal 'i=[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59]' 'lat=(0,1,2)' forms=S
plant	python ws.py plant suite=bal 'i=[0,1,2,3,4,5,6,7,8,9]' 'lat=(1,)' forms=S plant=1e-10
ref0	python rf.py ref0 thin '[0, 8, 16, 24, 32]'
ref1	python rf.py ref1 thin '[1, 9, 17, 25, 33]'
ref2	python rf.py ref2 thin '[2, 10, 18, 26, 34]'
ref3	python rf.py ref3 thin '[3, 11, 19, 27, 35]'
ref4	python rf.py ref4 thin '[4, 12, 20, 28, 36]'
ref5	python rf.py ref5 thin '[5, 13, 21, 29, 37]'
ref6	python rf.py ref6 thin '[6, 14, 22, 30, 38]'
ref7	python rf.py ref7 thin '[7, 15, 23, 31, 39]'
refh	python rf.py refh hole '[1,2,3,4,5,6]'
