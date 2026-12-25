tip0	python acc.py tip 0 2 8,16,32 64
tip1	python acc.py tip 2 4 8,16,32 64
tip2	python acc.py tip 4 6 8,16,32 64
tip3	python acc.py tip 6 8 8,16,32 64
tip4	python acc.py tip 8 10 8,16,32 64
tip5	python acc.py tip 10 12 8,16,32 64
pose0	python acc.py pose1 50 53 8,16,32 64
pose1	python acc.py pose1 53 56 8,16,32 64
pose2	python acc.py pose1 56 59 8,16,32 64
pose3	python acc.py pose1 59 62 8,16,32 64
seal0	python acc.py seal1 0 3 8,16,32
seal1	python acc.py seal1 3 6 8,16,32
seal2	python acc.py seal1 6 9 8,16,32
mdisc0	python mot.py disc B .01 R3 8 0.8 4,16,64,256 2
mdisc0b	python mot.py disc B .01 R3 8 0.8 1024 2
mdisc8	python mot.py disc B .01 R3 8 80 4,16,64,256 2
mdisc8b	python mot.py disc B .01 R3 8 80 1024 2
mbox0	python mot.py box B .01 R3 8 0.8 4,16,64,256 2
mbox0b	python mot.py box B .01 R3 8 0.8 1024 2
mbox8	python mot.py box B .01 R3 8 80 4,16,64,256 2
mbox8b	python mot.py box B .01 R3 8 80 1024 2
