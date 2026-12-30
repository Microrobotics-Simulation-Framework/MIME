r9ga2-h1	SCENE=glide python t6.py F2 128 6 .1 .05 trace 100
r9ga2-h2	SCENE=glide python t6.py F2 128 6 .1 .025 trace 100
r9ga2-h3	SCENE=glide python t6.py F2 128 6 .1 .0125 trace 100
r9ga2-h4	SCENE=glide python t6.py F2 128 6 .1 .025 full 100 && SCENE=glide python t6.py F2 128 6 .1 .025 inside 100 && SCENE=glide python t6.py F2 128 6 .1 .05 full 100
r9ga2-h5	SCENE=glide python t6.py F2 128 6 .1 .05 dg 100 && SCENE=glide python t6.py F2 128 6 .1 .025 dg 100
r9ga2-h6	SCENE=glide python t6.py F2 128 6 .1 .025 explicit 100
r9ga2-h7	SCENE=glide python t6.py F3 128 12 .5 .05 trace 100 4,6,4 && SCENE=glide python t6.py F3 128 12 .5 .025 trace 100 4,6,4
r9ga2-h8	SCENE=glide python t6.py F3 128 12 .5 .025 full 100 4,6,4 && SCENE=glide python t6.py F3 128 12 .5 .025 dg 100 4,6,4
