r11rad-2-a	mkdir -p out ; python run11.py pushed_FLAGSHIP FLAGSHIP .05 out/pushed_F_.05.json who=rad prog=rad soft=rsoft
r11rad-2-b	mkdir -p out ; python run11.py glide_soft_G10000_FLAGSHIP FLAGSHIP .05 out/glide_F_.05.json who=rad prog=rad soft=rsoft
r11rad-2-c	mkdir -p out ; for s in stop-in stop-on go-in go-on ; do for p in FLAGSHIP HARD ; do for d in .05 .025 ; do python run11.py $s $p $d out/"$s"_"$p"_$d.json who=rad prog=rad ; done ; done ; done
