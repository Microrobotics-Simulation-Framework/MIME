"""run lists: name -> (program, arguments)"""
ARMS = {'c3n8': ('ml', '--gap 0.003 --ninv 8 --theta 20 --cells'),
 'c3n16': ('ml', '--gap 0.003 --ninv 16 --theta 20 --cells'),
 'c4n8': ('ml', '--gap 0.0001 --ninv 8 --theta 20 --cells'),
 'c4n16': ('ml', '--gap 0.0001 --ninv 16 --theta 20 --cells'),
 'c9n16': ('ml', '--gap 1e-3 --ninv 16 --theta 30 --cells'),
 'c9n8': ('ml', '--gap 1e-3 --ninv 8 --theta 30 --cells'),
 'cal16': ('ml', '--gap 3e-3 --ninv 16 --cells'),
 'ccc16': ('ml', '--ninv 16 --cells')}
