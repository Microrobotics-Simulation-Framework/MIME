f0	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f0.json
f1	mkdir -p out && python run3.py 1 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f1.json
f2	mkdir -p out && python run3.py 2 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f2.json
f3	mkdir -p out && python run3.py 3 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f3.json
f4	mkdir -p out && python run3.py 4 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f4.json
f5	mkdir -p out && python run3.py 5 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f5.json
f6	mkdir -p out && python run3.py 6 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f6.json
f7	mkdir -p out && python run3.py 7 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f7.json
f8	mkdir -p out && python run3.py 8 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f8.json
f9	mkdir -p out && python run3.py 9 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f9.json
f10	mkdir -p out && python run3.py 10 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f10.json
f11	mkdir -p out && python run3.py 11 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f11.json
f12	mkdir -p out && python run3.py 12 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f12.json
f13	mkdir -p out && python run3.py 13 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f13.json
f14	mkdir -p out && python run3.py 14 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f14.json
f15	mkdir -p out && python run3.py 15 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,white,ritz --steps 30 --out out/f15.json
c0	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c0.json
c1	mkdir -p out && python run3.py 1 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c1.json
c3	mkdir -p out && python run3.py 3 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c3.json
c4	mkdir -p out && python run3.py 4 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c4.json
c6	mkdir -p out && python run3.py 6 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c6.json
c7	mkdir -p out && python run3.py 7 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c7.json
c13	mkdir -p out && python run3.py 13 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c13.json
c14	mkdir -p out && python run3.py 14 3 --h 1 --m 3 --ecc 3.97 --kcut=-1 --do lu,bcg,ritz --steps 30 --out out/c14.json
n0	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.97 --kcut=0 --do lu,bcg --steps 30 --out out/n0.json
n3	mkdir -p out && python run3.py 3 3 --h 1 --m 3 --ecc 3.97 --kcut=0 --do lu,bcg --steps 30 --out out/n3.json
n6	mkdir -p out && python run3.py 6 3 --h 1 --m 3 --ecc 3.97 --kcut=0 --do lu,bcg --steps 30 --out out/n6.json
g0	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.99 --do lu,bcg,ritz --steps 30 --out out/g0.json
g3	mkdir -p out && python run3.py 3 3 --h 1 --m 3 --ecc 3.99 --do lu,bcg,ritz --steps 30 --out out/g3.json
g6	mkdir -p out && python run3.py 6 3 --h 1 --m 3 --ecc 3.99 --do lu,bcg,ritz --steps 30 --out out/g6.json
b_nopatch	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,nopatch --steps 20 --out out/b_nopatch.json
b_notree	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,notree --steps 20 --out out/b_notree.json
b_onecell	mkdir -p out && python run3.py 0 3 --h 1 --m 3 --ecc 3.97 --do lu,bcg,onecell --steps 20 --out out/b_onecell.json
d0	mkdir -p out && python dense3.py 0 1 --every 0 --out out/d0.json
d3	mkdir -p out && python dense3.py 3 1 --every 0 --out out/d3.json
d6	mkdir -p out && python dense3.py 6 1 --every 0 --out out/d6.json
