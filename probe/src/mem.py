"""mem.py run11's words: the same run; for every new kind of Pardiso factor: rows, entries, filled entries, memory the solver reports (GB): max(iparm 15, iparm 16 + iparm 17), iparm 63 = nothing out of core"""
import sys, step as st, collections, run11, count
P = st.PyPardisoSolver; old = count.install; seen = {}
def install(*a):
    old(*a); c = P._call_pardiso
    def call(s, A, b):
        ph = s.phase; r = c(s, A, b)
        if ph in (12, 11, 13): k = ('sym' if s.mtype == 2 else 'unsym', A.shape[0]); g = max(int(s.iparm[14]), int(s.iparm[15])+int(s.iparm[16]))/2**20; z = seen.setdefault(k, [0, 0, 0, 0.]); z[0] += 1; z[1] = A.nnz; z[2] = max(z[2], int(s.iparm[17])); z[3] = max(z[3], g)
        return r
    P._call_pardiso = call
count.install = install
run11.main(sys.argv[1:])
for k, z in seen.items(): print('FACTOR', *k, 'times', z[0], 'entries', z[1], 'fill', z[2], 'GB %.3f' % z[3])
