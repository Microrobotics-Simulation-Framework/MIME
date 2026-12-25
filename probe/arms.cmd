q0	mkdir -p out && python chk_geom.py sphere 0-20 out/sphere.json plant && python chk_geom.py plate 0-20 out/plate.json plant
q1	mkdir -p out && python chk_geom.py ellipsoid 0-20 out/ellipsoid.json plant && python chk_geom.py two 0-20 out/two.json plant
q2	mkdir -p out && python chk_geom.py capsule 0-20 out/capsule.json plant && python chk_geom.py finned 0-20 out/finned.json plant
q3	mkdir -p out && python chk_geom.py box 0-20 out/box.json plant && python chk_geom.py mixed 0-20 out/mixed.json plant
