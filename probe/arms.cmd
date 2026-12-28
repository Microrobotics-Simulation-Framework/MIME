r6sce-xd1	timeout 4300 python carry.py straight-dense-b 0.6666666666666666 2 4 4 straight-dense-b_h0.667.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2,inward=True)' || true
r6sce-xd2	timeout 4300 python carry.py slant-dense-b 0.6666666666666666 2 4 4 slant-dense-b_h0.667.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2,inward=True)' || true
r6sce-xd3	timeout 4300 python carry.py straight-dense-a 0.6666666666666666 2 4 4 straight-dense-a_h0.667.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2,inward=True)' || true
r6sce-xd4	timeout 4300 python carry.py straight-dense-b 0.5 2 4 4 straight-dense-b_h0.5.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2,inward=True)' || true
