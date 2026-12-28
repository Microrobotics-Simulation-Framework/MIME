u1a	for g in "2 12" "3 18" "4 24" "5 32"; do python tmac.py al063-mid-b $g 3 al_${g% *}.npz 1e-6 2; done
u1b	for g in "5 8" "5 12" "10 18" "10 24"; do python tmac.py ac063-1000-b $g 3 ac_${g#* }.npz 1e-6 2; done
u1c	for g in "2 12" "4 24" "6 36" "8 48"; do python tmac.py rz05-1000-b $g 3 rz_${g% *}.npz 1e-6 2; python tmac.py rx05-1000-b $g 3 rx_${g% *}.npz 1e-6 2; done
