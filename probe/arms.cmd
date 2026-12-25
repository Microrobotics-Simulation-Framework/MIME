film0	mkdir -p out && python -B film.py 0-15 out/film0.jsonl none,BW,bn,bn/s
film1	mkdir -p out && python -B film.py 15-30 out/film1.jsonl none,BW,bn,bn/s
film2	mkdir -p out && python -B film.py 30-45 out/film2.jsonl none,BW,bn,bn/s
film3	mkdir -p out && python -B film.py 45-60 out/film3.jsonl none,BW,bn,bn/s
wall0	mkdir -p out && python -B wall.py 0-10 out/wall0.jsonl none,BW,bn,none/s,BW1/s,bn1/s,BW/s,bn/s
wall1	mkdir -p out && python -B wall.py 10-20 out/wall1.jsonl none,BW,bn,none/s,BW1/s,bn1/s,BW/s,bn/s
wall2	mkdir -p out && python -B wall.py 20-30 out/wall2.jsonl none,BW,bn,none/s,BW1/s,bn1/s,BW/s,bn/s
wallr	mkdir -p out && for h in 0.5 0.25; do python -B wall.py 0-10 out/wallr_$h.jsonl none,none/s,bn1/s,bn/s $h; done
ev0	mkdir -p out && python -B ev.py 710 square 0.8 out/ev0.json none,BW,bn,BWcell,none/s,bn/s
ev1	mkdir -p out && python -B ev.py 711 tri 0.8 out/ev1.json none,BW,bn,BWcell,none/s,bn/s
ev2	mkdir -p out && python -B ev.py 712 plate 0.8 out/ev2.json none,BW,bn,BWcell,none/s,bn/s
ev3	mkdir -p out && python -B ev.py 713 wedge 0.8 out/ev3.json none,BW,bn,BWcell,none/s,bn/s
ev4	mkdir -p out && python -B ev.py 714 pair 0.8 out/ev4.json none,BW,bn,BWcell,none/s,bn/s
ev5	mkdir -p out && python -B ev.py 715 wall 0.5 out/ev5.json none,BW,bn,BWcell,none/s,bn/s
ev6	mkdir -p out && python -B ev.py 716 square 0.8 out/ev6.json none,BW,bn,BWcell,none/s,bn/s
ev7	mkdir -p out && python -B ev.py 717 tri 0.8 out/ev7.json none,BW,bn,BWcell,none/s,bn/s
ev8	mkdir -p out && python -B ev.py 718 plate 0.8 out/ev8.json none,BW,bn,BWcell,none/s,bn/s
ev9	mkdir -p out && python -B ev.py 719 wedge 0.8 out/ev9.json none,BW,bn,BWcell,none/s,bn/s
ev10	mkdir -p out && python -B ev.py 720 pair 0.8 out/ev10.json none,BW,bn,BWcell,none/s,bn/s
ev11	mkdir -p out && python -B ev.py 721 wall 0.5 out/ev11.json none,BW,bn,BWcell,none/s,bn/s
ev12	mkdir -p out && python -B ev.py 722 square 0.8 out/ev12.json none,BW,bn,BWcell,none/s,bn/s
ev13	mkdir -p out && python -B ev.py 723 tri 0.8 out/ev13.json none,BW,bn,BWcell,none/s,bn/s
ev14	mkdir -p out && python -B ev.py 724 plate 0.8 out/ev14.json none,BW,bn,BWcell,none/s,bn/s
ev15	mkdir -p out && python -B ev.py 725 wedge 0.8 out/ev15.json none,BW,bn,BWcell,none/s,bn/s
ev16	mkdir -p out && python -B ev.py 726 pair 0.8 out/ev16.json none,BW,bn,BWcell,none/s,bn/s
ev17	mkdir -p out && python -B ev.py 727 wall 0.5 out/ev17.json none,BW,bn,BWcell,none/s,bn/s
