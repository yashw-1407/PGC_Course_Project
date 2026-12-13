// CUDA C++ for batch 1, contiguous NCHW FP32, depth multiplier 1.
// Batch normalization is folded into filter and bias before inference.
__device__ __forceinline__ float clip6(float a) {
    return a < 0.f ? 0.f : (a > 6.f ? 6.f : a);
}
extern "C" __global__ void direct(const float* x,const float* w,const float* b,
                                 float* out,int H,int S,int fuse,int column) {
    int D=H/S, c=blockIdx.z;
    int i=blockIdx.y*blockDim.y+threadIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    // Column mapping is a control for the memory coalescing experiment.
    if(column){int tmp=i; i=j; j=tmp;}
    if(i>=D || j>=D) return;
    float sum=b[c];
    #pragma unroll
    for(int u=0;u<3;u++){
        #pragma unroll
        for(int v=0;v<3;v++){
            int r=i*S+u-1, k=j*S+v-1;
            if(r>=0 && r<H && k>=0 && k<H)
                sum+=x[(c*H+r)*H+k]*w[c*9+u*3+v];
        }
    }
    out[(c*D+i)*D+j]=fuse ? clip6(sum) : sum;
}
extern "C" __global__ void activate(float* out,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id<n) out[id]=clip6(out[id]);
}
extern "C" __global__ void tiled(const float* x,const float* w,const float* b,
                                float* out,int H,int S){
    extern __shared__ float patch[];
    int B=blockDim.x,A=blockDim.y,c=blockIdx.z,D=H/S;
    int width=(B-1)*S+3,height=(A-1)*S+3;
    int row=blockIdx.y*A,col=blockIdx.x*B;
    // Consecutive threads fetch adjacent patch entries, including the halo.
    for(int p=threadIdx.y*B+threadIdx.x;p<width*height;p+=A*B){
        int r=row*S+p/width-1,k=col*S+p%width-1;
        patch[p]=(r>=0 && r<H && k>=0 && k<H)? x[(c*H+r)*H+k]:0.f;
    }
    __syncthreads();
    int i=row+threadIdx.y,j=col+threadIdx.x;
    if(i>=D || j>=D) return;
    float sum=b[c];
    #pragma unroll
    for(int u=0;u<3;u++){
        #pragma unroll
        for(int v=0;v<3;v++)
            sum+=patch[(threadIdx.y*S+u)*width+threadIdx.x*S+v]*w[c*9+u*3+v];
    }
    out[(c*D+i)*D+j]=clip6(sum);
}
