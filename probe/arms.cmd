film0	mkdir -p out && python -B film.py 0-15 out/film0.jsonl none,bnp,bnp/s
film1	mkdir -p out && python -B film.py 15-30 out/film1.jsonl none,bnp,bnp/s
film2	mkdir -p out && python -B film.py 30-45 out/film2.jsonl none,bnp,bnp/s
film3	mkdir -p out && python -B film.py 45-60 out/film3.jsonl none,bnp,bnp/s
wall0	mkdir -p out && python -B wall.py 0-12 out/wall0.jsonl none,none/s,bnp,bnp/s
wall1	mkdir -p out && python -B wall.py 12-24 out/wall1.jsonl none,none/s,bnp,bnp/s
ev0	mkdir -p out && python -B ev.py 730 square 0.8 out/ev0.json none,bnp,none/s,bnp/s,bn/s
ev1	mkdir -p out && python -B ev.py 731 tri 0.8 out/ev1.json none,bnp,none/s,bnp/s,bn/s
ev2	mkdir -p out && python -B ev.py 732 plate 0.8 out/ev2.json none,bnp,none/s,bnp/s,bn/s
ev3	mkdir -p out && python -B ev.py 733 wedge 0.8 out/ev3.json none,bnp,none/s,bnp/s,bn/s
ev4	mkdir -p out && python -B ev.py 734 pair 0.8 out/ev4.json none,bnp,none/s,bnp/s,bn/s
ev5	mkdir -p out && python -B ev.py 735 wall 0.5 out/ev5.json none,bnp,none/s,bnp/s,bn/s
ev6	mkdir -p out && python -B ev.py 736 square 0.8 out/ev6.json none,bnp,none/s,bnp/s,bn/s
ev7	mkdir -p out && python -B ev.py 737 tri 0.8 out/ev7.json none,bnp,none/s,bnp/s,bn/s
ev8	mkdir -p out && python -B ev.py 738 plate 0.8 out/ev8.json none,bnp,none/s,bnp/s,bn/s
ev9	mkdir -p out && python -B ev.py 739 wedge 0.8 out/ev9.json none,bnp,none/s,bnp/s,bn/s
ev10	mkdir -p out && python -B ev.py 740 pair 0.8 out/ev10.json none,bnp,none/s,bnp/s,bn/s
ev11	mkdir -p out && python -B ev.py 741 wall 0.5 out/ev11.json none,bnp,none/s,bnp/s,bn/s
ev12	mkdir -p out && python -B ev.py 742 square 0.8 out/ev12.json none,bnp,none/s,bnp/s,bn/s
ev13	mkdir -p out && python -B ev.py 743 tri 0.8 out/ev13.json none,bnp,none/s,bnp/s,bn/s
ev14	mkdir -p out && python -B ev.py 744 plate 0.8 out/ev14.json none,bnp,none/s,bnp/s,bn/s
ev15	mkdir -p out && python -B ev.py 745 wedge 0.8 out/ev15.json none,bnp,none/s,bnp/s,bn/s
ev16	mkdir -p out && python -B ev.py 746 pair 0.8 out/ev16.json none,bnp,none/s,bnp/s,bn/s
ev17	mkdir -p out && python -B ev.py 747 wall 0.5 out/ev17.json none,bnp,none/s,bnp/s,bn/s
