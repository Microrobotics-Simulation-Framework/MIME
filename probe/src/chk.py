import numpy as np, two
P = np.array([[0, 0], [2, 0], [2, 1], [0, 1.]]); r = np.random.default_rng(1); x = r.uniform(-1, 3, (400, 2)); x = x[~((x[:, 0] > 0) & (x[:, 0] < 2) & (x[:, 1] > 0) & (x[:, 1] < 1))]; e = 1e-5
j = lambda z: two.mean(z, P); a = j(x); g = [(j(x+v)-j(x-v))/2/e for v in (np.array([e, 0]), np.array([0, e]))]
print('slopes', abs(a[1]-g[0][0]).max(), abs(a[2]-g[1][0]).max(), abs((a[3]-g[0][1])/(1+abs(a[3]))).max(), abs((a[4]-g[0][2])/(1+abs(a[4]))).max(), abs((a[5]-g[1][2])/(1+abs(a[5]))).max())
print('near face', two.mean(np.array([[1., -1e-2], [1, -1e-3], [1, -1e-6], [2.5, 0], [2.5, 1e-9]]), P)[0])
k = np.r_[[0.]*3, 0, .1, .3, 1, 2, 3, [3.]*3]; y = r.uniform(0, 3, 50); i, a, b, c = two.spline(k, y); i2, a2, b2, c2 = two.spline(k, y+1e-6); m = i == i2; print('spline', abs(a.sum(0)-1).max(), abs((a2-a)/1e-6-b)[:, m].max(), abs((b2-b)/1e-6-c)[:, m].max())
