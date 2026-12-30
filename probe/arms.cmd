b0	python ale9.py glide-disc FLAGSHIP dt=.025 f=1; python ale9.py glide-disc FLAGSHIP dt=.05 f=1 order=1
b1	python ale9.py glide-disc FLAGSHIP dt=.0125 f=1
b2	python ale9.py glide-disc FLAGSHIP dt=.0125 f=1.5; python ale9.py glide-disc FLAGSHIP dt=.025 f=1 order=1; python ale9.py glide-disc FLAGSHIP dt=.0125 f=1.5 order=1
b3	python ale9.py glide-box FLAGSHIP dt=.025 f=1; python ale9.py glide-box FLAGSHIP dt=.05 f=1 order=1
b4	python ale9.py glide-box FLAGSHIP dt=.0125 f=1
b5	python ale9.py glide-box FLAGSHIP dt=.0125 f=1.5; python ale9.py glide-box FLAGSHIP dt=.025 f=1 order=1; python ale9.py glide-box FLAGSHIP dt=.0125 f=1.5 order=1
b6	python ale9.py glide-box-floor FLAGSHIP dt=.025 f=1; python ale9.py glide-box-floor FLAGSHIP dt=.05 f=1 order=1
