r9scb-2-g1	python glref.py sc/glide-box.json FLAGSHIP dt=.0125 f=1 T=1 save=.4 ; python glref.py sc/glide-disc.json FLAGSHIP dt=.0125 f=1 T=1 save=.4
r9scb-2-g2	python glref.py sc/glide-box.json FLAGSHIP dt=.0125 f=1.5 T=1 ; python glref.py sc/glide-disc.json FLAGSHIP dt=.0125 f=1.5 T=1 ; python glref.py sc/glide-box.json FLAGSHIP dt=.025 f=1.5 T=1 ; python glref.py sc/glide-disc.json FLAGSHIP dt=.025 f=1.5 T=1 ; for d in .05 .025 ; do python glref.py sc/glide-box.json FLAGSHIP dt=$d f=1.5 T=1 order=1 ; python glref.py sc/glide-disc.json FLAGSHIP dt=$d f=1.5 T=1 order=1 ; done
r9scb-2-g3	python glref.py sc/glide-box.json HARD dt=.0125 f=1.5 T=1 save=.4
r9scb-2-g4	python glref.py sc/glide-disc.json HARD dt=.0125 f=1.5 T=1 save=.4
r9scb-2-g5	python glref.py sc/glide-box.json HARD dt=.00625 f=1.5 T=.7
r9scb-2-g6	python glref.py sc/glide-box.json HARD dt=.0125 f=1 T=.7
