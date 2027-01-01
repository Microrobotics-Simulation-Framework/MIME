a	mkdir -p out ; timeout 3500 python run11.py glide_soft_G10000_FLAGSHIP FLAGSHIP .05 out/c_gli_F.json who=new prog=new soft=newsoft limit=55  ; true
b	mkdir -p out ; timeout 3500 python run11.py pushed_FLAGSHIP FLAGSHIP .05 out/c_pushed_F.json who=new prog=new soft=newsoft limit=55  ; true
c	mkdir -p out ; timeout 3500 python run11.py corner FLAGSHIP .05 out/c_corner_F.json who=new prog=new soft=newsoft limit=55  ; timeout 3500 python run11.py faces FLAGSHIP .05 out/c_faces_F.json who=new prog=new soft=newsoft limit=55  ; true
