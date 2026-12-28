"""python move5.py OUT CASE level dt [be]: move2.py unchanged, with the fresh scenes"""
import sys, softcase as C, move2, softfe
def case(n): z = C.scene(n); return dict(room=(6., 4.), c=z['c'], h=z['h'], rho=z['rho'], mu=1., G=z['G'], T=z['T'], f=lambda X, t: C.push(z, X, t))
if __name__ == '__main__': a = sys.argv; move2.case = case; k, r = move2.march(a[2], float(a[3]), float(a[4]), *a[5:7], out=a[1]); print(k[:14]); print(r[::4, :14].round(4))
