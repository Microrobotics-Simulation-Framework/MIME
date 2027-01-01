r11bld-1-a	python today.py disc-glide HARD .05 out/disc-glide_H_old.json room=old ; python today.py disc-glide HARD .05 out/disc-glide_H_even.json room=even ; python today.py disc-glide FLAGSHIP .05 out/disc-glide_F_old.json room=old ; python today.py disc-glide FLAGSHIP .05 out/disc-glide_F_even.json room=even
r11bld-1-b	python today.py box-glide HARD .05 out/box-glide_H_old.json room=old ; python today.py box-glide HARD .05 out/box-glide_H_even.json room=even
r11bld-1-c	python today.py strand HARD .05 out/strand_H_old.json room=old ; python today.py strand HARD .05 out/strand_H_even.json room=even
r11bld-1-d	python today.py strand HARD .05 out/strand_H_evenH.5.json room=even H=.5 ; python today.py strand FLAGSHIP .05 out/strand_F_even.json room=even
r11bld-1-e	python today.py strand FLAGSHIP .05 out/strand_F_old.json room=old ; python today.py box-glide FLAGSHIP .05 out/box-glide_F_even.json room=even
r11bld-1-f	python today.py corner HARD .05 out/corner_H_old.json room=old ; python today.py corner HARD .05 out/corner_H_even.json room=even
