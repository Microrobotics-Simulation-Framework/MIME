w0	python -W ignore sjudge.py mform_r6mt3 1 .37 .21 out.jsonl fresh:1798422502:M_high fresh:1798422502:S_egg_inward fresh:1798422502:C_gap fresh:1798422502:T_bent
x0	python -W ignore sjudge.py mform_r6mt3 .5 .37 .21 out.jsonl fresh:1798422502:M_mid
w1	python -W ignore sjudge.py mform_r6mt3 1 .07 .63 out.jsonl fresh:1798422502:M_high fresh:1798422502:S_egg_inward fresh:1798422502:C_gap fresh:1798422502:T_bent
x1	python -W ignore sjudge.py mform_r6mt3 .5 .07 .63 out.jsonl fresh:1798422502:M_mid
y0	python -W ignore polys.py mform_r6mt3 out.jsonl 25:1 26:1 32:1 48:1 96:1 8:1
y1	python -W ignore polys.py mform_r6mt3 out.jsonl 12:1 16:1
