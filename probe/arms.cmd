r6w_plate_s1	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_plate_s1	python qs2.py n=24 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_plate_s3	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.35 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_plate_s3	python qs2.py n=24 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.35 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_plate_s7	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.71 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_plate_s7	python qs2.py n=24 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.71 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_plate_t	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' ang=26.565 o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_plate_t	python qs2.py n=24 'phys=[[[3,3,0.1],[5,5,0.6]]]' ang=26.565 o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_plate_g	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' ang=35 'axis=[1,2,3]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_plate_g	python qs2.py n=24 'phys=[[[3,3,0.1],[5,5,0.6]]]' ang=35 'axis=[1,2,3]' o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_cube_s1	python qs2.py n=8,12,16 'phys=[[[3,3,0.5],[5,5,2.5]]]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_cube_s1	python qs2.py n=24 'phys=[[[3,3,0.5],[5,5,2.5]]]' o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_cube_s3	python qs2.py n=8,12,16 'phys=[[[3,3,0.5],[5,5,2.5]]]' o=0.35 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_cube_s3	python qs2.py n=24 'phys=[[[3,3,0.5],[5,5,2.5]]]' o=0.35 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_cube_s7	python qs2.py n=8,12,16 'phys=[[[3,3,0.5],[5,5,2.5]]]' o=0.71 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_cube_s7	python qs2.py n=24 'phys=[[[3,3,0.5],[5,5,2.5]]]' o=0.71 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_cube_t	python qs2.py n=8,12,16 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=26.565 o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_cube_t	python qs2.py n=24 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=26.565 o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_cube_g	python qs2.py n=8,12,16 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=35 'axis=[1,2,3]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=n,c w=3 ws=3
r6x_cube_g	python qs2.py n=24 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=35 'axis=[1,2,3]' o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
r6w_plate_harm	python qs2.py n=8,12,16,24 'phys=[[[3,3,0.1],[5,5,0.6]]]' o=0.137 wall=harm ds=3 film=elim mode=4 arms=c w=3 ws=3 mx=300
