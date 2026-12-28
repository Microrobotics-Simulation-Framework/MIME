// point kernels: smooth wall distance of a box (surface integral of 1/r^3), wall factors, flow = curl of a potential
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
typedef long double LD;
template<int O> struct Tab { static constexpr int N = (O+1)*(O+2)*(O+3)/6; int e[N][3]; int id[O+1][O+1][O+1]; int np; int pa[400], pb[400], pc[400];
  Tab(){ int n=0; for(int s=0;s<=O;s++) for(int a=s;a>=0;a--) for(int b=s-a;b>=0;b--){ e[n][0]=a;e[n][1]=b;e[n][2]=s-a-b; id[a][b][s-a-b]=n++; }
    np=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ int a=e[i][0]+e[j][0],b=e[i][1]+e[j][1],c=e[i][2]+e[j][2]; if(a+b+c<=O){pa[np]=i;pb[np]=j;pc[np++]=id[a][b][c];} } } };
static const Tab<3> T3; static const Tab<2> T2;
template<int O> const Tab<O>& tab(); template<> const Tab<3>& tab<3>(){return T3;} template<> const Tab<2>& tab<2>(){return T2;}
// Taylor coefficients (derivatives over factorials), order: 1; x y z; xx xy xz yy yz zz; ...
template<class T,int O> struct J { static constexpr int N=(O+1)*(O+2)*(O+3)/6; T v[N]; J(T c=0){ for(int i=0;i<N;i++) v[i]=0; v[0]=c; } };
template<class T,int O> J<T,O> operator*(const J<T,O>&a,const J<T,O>&b){ J<T,O> r; const auto&t=tab<O>(); for(int k=0;k<t.np;k++) r.v[t.pc[k]]+=a.v[t.pa[k]]*b.v[t.pb[k]]; return r; }
template<class T,int O> J<T,O> operator+(J<T,O> a,const J<T,O>&b){ for(int i=0;i<J<T,O>::N;i++) a.v[i]+=b.v[i]; return a; }
template<class T,int O> J<T,O> operator-(J<T,O> a,const J<T,O>&b){ for(int i=0;i<J<T,O>::N;i++) a.v[i]-=b.v[i]; return a; }
template<class T,int O> J<T,O> sc(J<T,O> a,T s){ for(int i=0;i<J<T,O>::N;i++) a.v[i]*=s; return a; }
template<class T,int O> J<T,O> comp(const J<T,O>&a,T f0,T f1,T f2,T f3){ J<T,O> d=a; d.v[0]=0; J<T,O> d2=d*d; J<T,O> r=sc(d,f1)+sc(d2,f2/2); if(O>=3) r=r+sc(d2*d,f3/6); r.v[0]+=f0; return r; }
template<class T,int O> J<T,O> inv(const J<T,O>&a){ T q=1/a.v[0]; return comp(a,q,-q*q,2*q*q*q,-6*q*q*q*q); }
template<class T,int O> J<T,O> jsqrt(const J<T,O>&a){ T s=std::sqrt(a.v[0]),q=1/a.v[0]; return comp(a,s,s*q/2,-s*q*q/4,3*s*q*q*q/8); }
template<class T,int O> J<T,O> jatan(const J<T,O>&a){ T x=a.v[0],w=1/(1+x*x); return comp(a,std::atan(x),w,-2*x*w*w,(6*x*x-2)*w*w*w); }
typedef J<double,2> D2; typedef J<double,3> D3;
static const LD PI=acosl(-1.0L);
template<class T> J<T,3> var(T x,int i){ J<T,3> r(x); r.v[1+i]=1; return r; }
// integral over the surface of the box of 1/r^3; distance = 2 pi / it
template<class T> D3 distT(const double*p,const double*lo,const double*hi){ J<T,3> S; J<T,3> q[3][2]; for(int i=0;i<3;i++){ q[i][0]=var((T)p[i]-(T)lo[i],i); q[i][1]=var((T)p[i]-(T)hi[i],i);} 
  J<T,3> sq[3][2]; for(int i=0;i<3;i++)for(int s=0;s<2;s++) sq[i][s]=q[i][s]*q[i][s];
  for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){ int s[3]={a,b,c}; J<T,3> r=jsqrt(sq[0][a]+sq[1][b]+sq[2][c]);
    for(int k=0;k<3;k++){ int i=(k+1)%3,j=(k+2)%3; T sg=(s[i]==s[j])?1:-1; J<T,3> xy=q[i][s[i]]*q[j][s[j]], zr=q[k][s[k]]*r; J<T,3> t;
      if(std::fabs(xy.v[0])<=std::fabs(zr.v[0])) t=jatan(xy*inv(zr)); else { T h=(xy.v[0]*zr.v[0]>0?(T)PI:-(T)PI)/2; t=sc(jatan(zr*inv(xy)),(T)-1); t.v[0]+=h; }
      S=S+sc(t*inv(q[k][s[k]]),sg); } }
  J<T,3> d=sc(inv(S),2*(T)PI); D3 o; for(int i=0;i<20;i++) o.v[i]=(double)d.v[i]; return o; }
// extra digits only near a face's plane, where large terms cancel
static D3 dist(const double*p,const double*lo,const double*hi){ double m=1e9; for(int i=0;i<3;i++) m=std::min(m,std::min(std::fabs(p[i]-lo[i]),std::fabs(p[i]-hi[i]))); return m<.05?distT<LD>(p,lo,hi):distT<double>(p,lo,hi); }
static D2 cut(const D3&a){ D2 r; for(int i=0;i<10;i++) r.v[i]=a.v[i]; return r; }
static D2 der(const D3&a,int k){ D2 r; for(int i=0;i<10;i++){ int e[3]={T2.e[i][0],T2.e[i][1],T2.e[i][2]}; e[k]++; r.v[i]=e[k]*a.v[T3.id[e[0]][e[1]][e[2]]]; } return r; }
struct Set { double lo[3],hi[3],blo[3],bhi[3],c[3],D,h; int nl,copies; double L[12]; };
static D2 one(1.0);
// factors: [chi, SrE_1..], [chi Sb, SbE_1..] x copies ; Sb last
static int factors(const double*p,const Set&s,bool body,D2*f){ D2 dr=cut(dist(p,s.lo,s.hi)); D3 d3; D2 db; double D=s.D; if(body){ d3=dist(p,s.blo,s.bhi); db=cut(d3); if(db.v[0]>=D) body=false; }
  auto pw=[&](const D2&d){ if(d.v[0]>=D) return D2(0.0); D2 t=one-sc(d*d,1/(D*D)); return t*t*t; };
  auto lift=[&](const D2&x){ return x*x*(D2(3.0)-sc(x,2.0)); };
  auto E=[&](const D2&d,double L){ double m=std::expm1(-d.v[0]/L),e=m+1; return comp(d,d.v[0]+L*m,-m,e/L,0.0); };
  D2 pr=pw(dr),Sb(0.0),Sr; if(body){ D2 pb=pw(db); D2 q=inv(pb*dr+pr*db+sc(db*dr,1/D)); Sb=lift(pb*dr*q); Sr=lift(pr*db*q); } else Sr=lift(pr*inv(pr+sc(dr,1/D)));
  D2 chi=one-Sb-Sr; int k=0; f[k++]=chi; for(int l=0;l<s.nl;l++) f[k++]=Sr*E(dr,s.L[l]);
  if(body){ D2 n[4]; n[0]=one; for(int i=0;i<3;i++) n[i+1]=der(d3,i); D2 g=chi*Sb; for(int c=0;c<s.copies;c++) f[k++]=g*n[c]; for(int l=0;l<s.nl;l++){ g=Sb*E(db,s.L[l]); for(int c=0;c<s.copies;c++) f[k++]=g*n[c]; } }
  else for(int i=0;i<(1+s.nl)*s.copies;i++) f[k++]=D2(0.0);
  f[k++]=Sb; return k; }
static void spl2(double t,double h,double b[3][3]){ b[0][0]=.5*(1-t)*(1-t); b[1][0]=.5+t-t*t; b[2][0]=.5*t*t; b[0][1]=(t-1)/h; b[1][1]=(1-2*t)/h; b[2][1]=t/h; b[0][2]=.5/(h*h); b[1][2]=-1/(h*h); b[2][2]=.5/(h*h); }  // coefficients: value, slope, half second slope
static void spl3(double t,double h,double b[4][3]){ double u=1-t; b[0][0]=u*u*u/6; b[1][0]=(3*t*t*t-6*t*t+4)/6; b[2][0]=(3*u*u*u-6*u*u+4)/6; b[3][0]=t*t*t/6; b[0][1]=-u*u/2/h; b[1][1]=(3*t*t-4*t)/2/h; b[2][1]=-(3*u*u-4*u)/2/h; b[3][1]=t*t/2/h; b[0][2]=u/2/h/h; b[1][2]=(3*t-2)/2/h/h; b[2][2]=(3*u-2)/2/h/h; b[3][2]=t/2/h/h; }
static D2 prod(const double*a,const double*b,const double*c){ D2 r; r.v[0]=a[0]*b[0]*c[0]; r.v[1]=a[1]*b[0]*c[0]; r.v[2]=a[0]*b[1]*c[0]; r.v[3]=a[0]*b[0]*c[1]; r.v[4]=a[2]*b[0]*c[0]; r.v[5]=a[1]*b[1]*c[0]; r.v[6]=a[1]*b[0]*c[1]; r.v[7]=a[0]*b[2]*c[0]; r.v[8]=a[0]*b[1]*c[1]; r.v[9]=a[0]*b[0]*c[2]; return r; }
static const int HI[3][3]={{4,5,6},{5,7,8},{6,8,9}};
static inline double H(const D2&g,int i,int j){ return i==j?2*g.v[HI[i][i]]:g.v[HI[i][j]]; }
// rows: 5 of the strain (sum of squares = 2 D:D), 3 of the speed.  du[i][j] = d_j u_i
static void rows(const double u[3],const double du[3][3],double sv,double su,double*o){ double a=du[0][0],b=du[1][1]; o[0]=sv*(a-b); o[1]=sv*std::sqrt(3.0)*(a+b); o[2]=sv*(du[0][1]+du[1][0]); o[3]=sv*(du[0][2]+du[2][0]); o[4]=sv*(du[1][2]+du[2][1]); for(int i=0;i<3;i++) o[5+i]=su*u[i]; }
static void curlc(const D2&g,int c,double u[3],double du[3][3]){ int a=(c+1)%3,b=(c+2)%3; // curl(g e_c): u_a = d_b g, u_b = -d_a g
  for(int i=0;i<3;i++){u[i]=0;for(int j=0;j<3;j++)du[i][j]=0;} u[a]=g.v[1+b]; u[b]=-g.v[1+a]; for(int j=0;j<3;j++){ du[a][j]=H(g,b,j); du[b][j]=-H(g,a,j);} }
static void curlA(const D2*A,double u[3],double du[3][3]){ for(int i=0;i<3;i++){u[i]=0;for(int j=0;j<3;j++)du[i][j]=0;} double x[3],d[3][3]; for(int c=0;c<3;c++){ curlc(A[c],c,x,d); for(int i=0;i<3;i++){u[i]+=x[i];for(int j=0;j<3;j++)du[i][j]+=d[i][j];} } }
static void crossG(const D2&f,const D2&S,double u[3],double du[3][3]){ for(int i=0;i<3;i++){ int a=(i+1)%3,b=(i+2)%3; u[i]=f.v[1+a]*S.v[1+b]-f.v[1+b]*S.v[1+a]; for(int j=0;j<3;j++) du[i][j]=H(f,a,j)*S.v[1+b]+f.v[1+a]*H(S,b,j)-H(f,b,j)*S.v[1+a]-f.v[1+b]*H(S,a,j); } }
static void rigid(const double*p,const double*c,int j,D2*A){ D2 r[3]; for(int i=0;i<3;i++){ r[i]=D2(p[i]-c[i]); r[i].v[1+i]=1; } A[0]=A[1]=A[2]=D2(0.0); if(j<3){ int a=(j+1)%3,b=(j+2)%3; A[a]=sc(r[b],-.5); A[b]=sc(r[a],.5); } else A[j-3]=sc(r[0]*r[0]+r[1]*r[1]+r[2]*r[2],-.5); }
static void loc(double x,double o,double h,int&i,double&t){ double y=(x-o)/h; i=(int)std::floor(y); t=y-i; }
extern "C" {
// all points must lie in one cell of the room's grid and one of the body's; B: 8*np rows, m+6 columns (column major)
void block(int64_t np,const double*P,const double*W,const Set*sp,int body,double visc,double mass,double*B){ const Set&s=*sp; int nr=1+s.nl, nk=(1+s.nl)*s.copies; int64_t R=8*np;
#pragma omp parallel for schedule(dynamic,16)
  for(int64_t q=0;q<np;q++){ const double*p=P+3*q; double sv=std::sqrt(W[q]*visc),su=std::sqrt(W[q]*mass); D2 f[80]; int n=factors(p,s,body,f); (void)n; double u[3],du[3][3]; int64_t col=0; double*o=B+8*q;
    for(int grid=0;grid<(body?2:1);grid++){ double b[3][3][3]; for(int i=0;i<3;i++){ int k;double t; loc(p[i],grid?s.c[i]:s.lo[i],s.h,k,t); spl2(t,s.h,b[i]); } D2 sp3[27]; int m=0; for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++) sp3[m++]=prod(b[0][i],b[1][j],b[2][k]);
      int k0=grid?nr:0,k1=grid?nr+nk:nr; for(int k=k0;k<k1;k++) for(int m=0;m<27;m++){ D2 g=f[k]*sp3[m]; for(int c=0;c<3;c++){ curlc(g,c,u,du); rows(u,du,sv,su,o+R*col); col++; } } }
    if(body){ const D2&Sb=f[nr+nk]; double b[3][4][3]; for(int i=0;i<3;i++){ int k;double t; loc(p[i],s.lo[i],s.h,k,t); spl3(t,s.h,b[i]); }
      for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++){ D2 g=prod(b[0][i],b[1][j],b[2][k]); crossG(g,Sb,u,du); rows(u,du,sv,su,o+R*col); col++; }
      for(int j=0;j<6;j++){ D2 A[3]; rigid(p,s.c,j,A); for(int c=0;c<3;c++) A[c]=A[c]*Sb; curlA(A,u,du); rows(u,du,sv,su,o+R*col); col++; } } } }
// flow of a solution at free points: nr3 = splines a direction (room), nb0/nb = first cell and splines of the body's grid; out: 3 speeds, 9 slopes
void flow(int64_t np,const double*P,const Set*sp,const int*nrm,const int*nb0,const int*nb,const double*X,const double*Q,double*out){ const Set&s=*sp; int nr=1+s.nl,nk=(1+s.nl)*s.copies; int64_t NR=(int64_t)nrm[0]*nrm[1]*nrm[2],NB=(int64_t)nb[0]*nb[1]*nb[2]; int64_t offB=3*NR*nr,offF=offB+3*NB*nk;
#pragma omp parallel for schedule(dynamic,64)
  for(int64_t q=0;q<np;q++){ const double*p=P+3*q; double U[3]={0,0,0},DU[3][3]={{0}}; double u[3],du[3][3]; auto add=[&](){ for(int i=0;i<3;i++){U[i]+=u[i];for(int j=0;j<3;j++)DU[i][j]+=du[i][j];} };
    bool in=true; for(int i=0;i<3;i++) in=in&&p[i]>s.blo[i]&&p[i]<s.bhi[i];
    if(in){ double r[3]; for(int i=0;i<3;i++) r[i]=p[i]-s.c[i]; for(int i=0;i<3;i++){ int a=(i+1)%3,b=(i+2)%3; U[i]=Q[i]+Q[3+a]*r[b]-Q[3+b]*r[a]; DU[i][b]+=Q[3+a]; DU[i][a]-=Q[3+b]; } }
    else { D2 f[80]; int cb[3],cr[3]; double tb[3],tr[3]; bool body=true; for(int i=0;i<3;i++){ loc(p[i],s.c[i],s.h,cb[i],tb[i]); loc(p[i],s.lo[i],s.h,cr[i],tr[i]); cb[i]-=nb0[i]; if(cb[i]<0||cb[i]+3>nb[i]) body=false; }
      factors(p,s,body,f); D2 A[3]={D2(0.0),D2(0.0),D2(0.0)};
      for(int grid=0;grid<(body?2:1);grid++){ double b[3][3][3]; for(int i=0;i<3;i++) spl2(grid?tb[i]:tr[i],s.h,b[i]); const int*c0=grid?cb:cr; const int*n=grid?nb:nrm; int64_t NN=grid?NB:NR; const double*x=X+(grid?offB:0); int k0=grid?nr:0,k1=grid?nr+nk:nr; D2 a[60][3];
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int l=0;l<3;l++){ D2 g=prod(b[0][i],b[1][j],b[2][l]); int64_t id=((int64_t)(c0[0]+i)*n[1]+c0[1]+j)*n[2]+c0[2]+l; for(int k=0;k<k1-k0;k++)for(int c=0;c<3;c++) a[k][c]=a[k][c]+sc(g,x[3*(NN*k+id)+c]); }
        for(int k=0;k<k1-k0;k++)for(int c=0;c<3;c++) A[c]=A[c]+a[k][c]*f[k0+k]; }
      if(body){ const D2&Sb=f[nr+nk]; for(int j=0;j<6;j++) if(Q[j]!=0){ D2 G[3]; rigid(p,s.c,j,G); for(int c=0;c<3;c++) A[c]=A[c]+sc(G[c]*Sb,Q[j]); }
        double b[3][4][3]; for(int i=0;i<3;i++) spl3(tr[i],s.h,b[i]); D2 F(0.0); for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int l=0;l<4;l++){ int64_t id=((int64_t)(cr[0]+i)*(nrm[1]+1)+cr[1]+j)*(nrm[2]+1)+cr[2]+l; F=F+sc(prod(b[0][i],b[1][j],b[2][l]),X[offF+id]); } crossG(F,Sb,u,du); add(); }
      curlA(A,u,du); add(); }
    for(int i=0;i<3;i++){ out[12*q+i]=U[i]; for(int j=0;j<3;j++) out[12*q+3+3*i+j]=DU[i][j]; } } }
void addlow(double*G,int64_t n,const double*S,int64_t ld,int64_t m,const int64_t*id){
#pragma omp parallel for schedule(dynamic,32)
  for(int64_t j=0;j<m;j++){ double*g=G+n*id[j]; const double*s=S+ld*j; for(int64_t i=j;i<m;i++) g[id[i]]+=s[i]; } }
void upper(double*G,int64_t n){
#pragma omp parallel for schedule(dynamic,32)
  for(int64_t b=0;b<n;b+=64) for(int64_t j=b;j<n;j+=1) for(int64_t i=b;i<std::min(b+64,j);i++) G[i+n*j]=G[j+n*i]; }
void dists(int64_t np,const double*P,const double*lo,const double*hi,double*o){ for(int64_t q=0;q<np;q++){ D3 d=dist(P+3*q,lo,hi); for(int i=0;i<20;i++) o[20*q+i]=d.v[i]; } }
}
