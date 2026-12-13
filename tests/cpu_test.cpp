#include <algorithm>
#include <cstdio>
#include <random>
#include <cassert>
#include <cmath>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__
bool loading;
#define __syncthreads() if(loading)return
struct dim{int x,y,z;};
dim blockIdx,threadIdx,blockDim;
float patch[4096];
#include "../cuda/kernels.cu"
int main(){
 std::mt19937 g(123);std::uniform_real_distribution<float> dist(-3,3);
 int H,C,S,D,N;
 while(scanf("%d,%d,%d,%d,%d",&H,&C,&S,&D,&N)==5){
 std::vector<float> x(H*H*C),w(9*C),b(C),y(C*D*D),ref(C*D*D);
 for(auto arr:{&x,&w,&b}) for(auto &v:*arr)v=dist(g);
 for(int c=0;c<C;c++)for(int i=0;i<D;i++)for(int j=0;j<D;j++){
 float val=b[c];
 for(int p=0;p<9;p++){
 int r=i*S+p/3-1,k=j*S+p%3-1;
 if(std::min(r,k)>=0 && std::max(r,k)<H)val+=x[c*H*H+r*H+k]*w[c*9+p];}
 ref[c*D*D+i*D+j]=std::clamp(val,0.f,6.f);}
 for(int m=0;m<5;m++){
 std::fill(y.begin(),y.end(),-1.f);
 int B=m==2?16:32,A=256/B;blockDim={B,A,1};
 for(int c=0;c<C;c++)for(int i=0;i*A<D;i++)for(int j=0;j*B<D;j++){
 blockIdx={j,i,c};
 for(int stage=m==2 || m==3;stage>=0;stage--){
 loading=stage;
 for(int t=0;t<256;t++){
 threadIdx={t%B,t/B,0};
 if(m<2 || m==4)direct(x.data(),w.data(),b.data(),y.data(),H,S,m==1,m==4);
 else tiled(x.data(),w.data(),b.data(),y.data(),H,S);}}}
 if(m==0 || m==4){blockDim={256,1,1};for(int i=0;i<(int)y.size()+255;i++){blockIdx.x=i/256;threadIdx.x=i%256;activate(y.data(),y.size());}}
 assert(ref==y);}
 printf("%d %d %d OK\n",H,C,S);}
}
