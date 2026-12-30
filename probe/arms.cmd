h0	python ale9.py glide-disc HARD dt=.025 f=1
h1	python ale9.py glide-disc HARD dt=.0125 f=1.5
h2	python ale9.py glide-box HARD dt=.025 f=1
h3	python ale9.py glide-box HARD dt=.0125 f=1.5
h4	python ale9.py spin-box HARD dt=.025 f=1
h5	python ale9.py spin-box HARD dt=.0125 f=1.5
h6	python ale9.py glide-disc HARD dt=.05 f=1.5 order=1; python ale9.py glide-disc HARD dt=.025 f=1.5 order=1
h7	python ale9.py spin-box HARD dt=.05 f=1.5 order=1; python ale9.py spin-box HARD dt=.025 f=1.5 order=1
