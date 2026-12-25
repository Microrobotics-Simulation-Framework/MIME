shut-new-a	python -W ignore mot.py shut 32,128 form=all mod=new
shut-new-b	python -W ignore mot.py shut 512 form=all mod=new
shut-old-a	python -W ignore mot.py shut 32,128 form=all mod=old
shut-old-b	python -W ignore mot.py shut 512 form=all mod=old
close-new-a	python -W ignore mot.py close 32,128 form=all mod=new
close-new-b	python -W ignore mot.py close 512 form=all mod=new
close-old-a	python -W ignore mot.py close 32,128 form=all mod=old
close-old-b	python -W ignore mot.py close 512 form=all mod=old
plate-new-a	python -W ignore mot.py plate 32,128 form=all mod=new
plate-new-b	python -W ignore mot.py plate 512 form=all mod=new
plate-old-a	python -W ignore mot.py plate 32,128 form=all mod=old
plate-old-b	python -W ignore mot.py plate 512 form=all mod=old
box-new-a	python -W ignore mot.py box 32,128 form=all mod=new
box-new-b	python -W ignore mot.py box 512 form=all mod=new
box-old-a	python -W ignore mot.py box 32,128 form=all mod=old
box-old-b	python -W ignore mot.py box 512 form=all mod=old
tri-new-a	python -W ignore mot.py tri 32,128 form=all mod=new
tri-new-b	python -W ignore mot.py tri 512 form=all mod=new
tri-old-a	python -W ignore mot.py tri 32,128 form=all mod=old
tri-old-b	python -W ignore mot.py tri 512 form=all mod=old
gap-new-a	python -W ignore mot.py gap 32,128 form=all mod=new
gap-new-b	python -W ignore mot.py gap 512 form=all mod=new
gap-old-a	python -W ignore mot.py gap 32,128 form=all mod=old
gap-old-b	python -W ignore mot.py gap 512 form=all mod=old
shut-ox-new	python -W ignore mot.py shut 32,128,512 form=all ox=0.15 L=.35 mod=new
shut-ox-old	python -W ignore mot.py shut 32,128,512 form=all ox=0.15 L=.35 mod=old
shut-cr1	python -W ignore mot.py shut 32,128,512 form=all CR=1 mod=new
plate-cr1	python -W ignore mot.py plate 32,128,512 form=all CR=1 mod=new
box-cr1	python -W ignore mot.py box 32,128,512 form=all CR=1 mod=new
tri-cr1	python -W ignore mot.py tri 32,128,512 form=all CR=1 mod=new
shut-xtie	python -W ignore mot.py shut 32,128,512 form=xtie mod=new
close-xtie	python -W ignore mot.py close 32,128,512 form=xtie mod=new
