pa1e6	python -W ignore con.py out.jsonl f=1 pads:1e-1:1e6 pads:3e-2:1e6 pads:1e-2:1e6 pads:3e-3:1e6 pads:1e-3:1e6 pads:1e-4:1e6 pads:1e-5:1e6 pads:1e-6:1e6
ps1e6	python -W ignore con.py out.jsonl f=1 pads:1e-1:1e6:.2 pads:1e-2:1e6:.2 pads:1e-3:1e6:.2 pads:1e-5:1e6:.2 pads:1e-6:1e6:.2
fl1e6	python -W ignore con.py out.jsonl f=1 floor:1e-1:1e6 floor:3e-2:1e6 floor:1e-2:1e6 floor:3e-3:1e6 floor:1e-3:1e6 floor:1e-4:1e6 floor:1e-5:1e6 floor:1e-6:1e6
di1e6	python -W ignore con.py out.jsonl f=1/.5 disc:1e-1:1e6 disc:3e-2:1e6 disc:1e-2:1e6 disc:3e-3:1e6 disc:1e-3:1e6 disc:1e-4:1e6 disc:1e-5:1e6 disc:1e-6:1e6
pa100	python -W ignore con.py out.jsonl f=1 pads:1e-1:100 pads:3e-2:100 pads:1e-2:100 pads:3e-3:100 pads:1e-3:100 pads:1e-4:100 pads:1e-5:100 pads:1e-6:100
ps100	python -W ignore con.py out.jsonl f=1 pads:1e-1:100:.2 pads:1e-2:100:.2 pads:1e-3:100:.2 pads:1e-5:100:.2 pads:1e-6:100:.2
fl100	python -W ignore con.py out.jsonl f=1 floor:1e-1:100 floor:3e-2:100 floor:1e-2:100 floor:3e-3:100 floor:1e-3:100 floor:1e-4:100 floor:1e-5:100 floor:1e-6:100
di100	python -W ignore con.py out.jsonl f=1/.5 disc:1e-1:100 disc:3e-2:100 disc:1e-2:100 disc:3e-3:100 disc:1e-3:100 disc:1e-4:100 disc:1e-5:100 disc:1e-6:100
rig	python -W ignore con.py out.jsonl f=1,rig=1 disc:1e-1:1e6 disc:3e-2:1e6 disc:1e-2:1e6 disc:3e-3:1e6 disc:1e-3:1e6 disc:1e-4:1e6 disc:1e-5:1e6 disc:1e-6:1e6 disc:1e-7:1e6 disc:1e-8:1e6 floor:1e-1:1e6 floor:3e-2:1e6 floor:1e-2:1e6 floor:3e-3:1e6 floor:1e-3:1e6 floor:1e-4:1e6 floor:1e-5:1e6 floor:1e-6:1e6 floor:1e-7:1e6 floor:1e-8:1e6
pah	python -W ignore con.py out.jsonl f=.5 pads:1e-1:100 pads:1e-3:100 pads:1e-6:100
sa100	python -W ignore con.py out.jsonl f=1 short:1:1e-6:100 short:.3:1e-6:100 short:.1:1e-6:100 short:.03:1e-6:100 short:.01:1e-6:100 short:.003:1e-6:100 short:.001:1e-6:100
sac	python -W ignore con.py out.jsonl f=1 short:1:1e-6:1e4 short:.3:1e-6:1e4 short:.1:1e-6:1e4 short:.03:1e-6:1e4 short:.01:1e-6:1e4 short:.003:1e-6:1e4 short:.001:1e-6:1e4
sb	python -W ignore con.py out.jsonl f=1 short:1:1e-3:100 short:.3:1e-3:100 short:.1:1e-3:100 short:.03:1e-3:100 short:.01:1e-3:100 short:.003:1e-3:100
sh	python -W ignore con.py out.jsonl f=.5 short:.1:1e-6:100 short:.01:1e-6:100 short:.001:1e-6:100
sl	python -W ignore con.py out.jsonl f=1 short:.02:1e-4:100 short:.005:1e-4:100 short:.0015:1e-4:100 short:.0005:1e-4:100 short:.0001:1e-4:100 short:0:1e-4:100 short:-.0001:1e-4:100 short:-.0005:1e-4:100 short:-.0015:1e-4:100 short:-.005:1e-4:100 short:-.02:1e-4:100 short:-.1:1e-4:100
ri100	python -W ignore con.py out.jsonl f=1/.5,gd=1000,q=.6 ring:.3:100 ring:.1:100 ring:.03:100 ring:.01:100 ring:.001:100 ring:1e-4:100 ring:1e-6:100
ri1e4	python -W ignore con.py out.jsonl f=1/.5,gd=1000,q=.6 ring:.3:1e4 ring:.1:1e4 ring:.03:1e4 ring:.01:1e4 ring:.001:1e4 ring:1e-4:1e4 ring:1e-6:1e4
ti	python -W ignore con.py out.jsonl f=1 tilt:.001:1e-4:1e6 tilt:.001:1e-4:100 tilt:.001:1e-6:1e6 tilt:.001:1e-6:100 tilt:.01:1e-4:1e6 tilt:.01:1e-4:100 tilt:.01:1e-6:1e6 tilt:.01:1e-6:100 tilt:.1:1e-4:1e6 tilt:.1:1e-4:100 tilt:.1:1e-6:1e6 tilt:.1:1e-6:100
