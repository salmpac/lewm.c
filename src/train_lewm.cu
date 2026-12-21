// nvcc -O3 -std=c++17 -arch=sm_90 -DFP16 train_lewm.cu -o train_lewm_native_fp16
// Omit -DFP16 for FP32. Add -DUSE_CUBLAS -lcublas to substitute vendor GEMMs.
// The FP16 kernels target SM80 and newer. For Hopper use -DHOPPER
// and replace -arch=sm_90 with -gencode arch=compute_90a,code=sm_90a.
#if defined(HOPPER) && (!defined(FP16) || defined(USE_CUBLAS))
#error "HOPPER requires -DFP16 without -DUSE_CUBLAS"
#endif
#if defined(TF32) && !defined(USE_CUBLAS)
#error "TF32 requires -DUSE_CUBLAS -lcublas"
#endif
// LeWorldModel (Maes et al.). Shared, fixed-shape training graph for C and CUDA.
// Row-major activations. Parameter order follows CleanJepa's named_parameters().
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(FP16) && !defined(USE_CUBLAS) && defined(HOPPER)
#define LEWM_SPLIT_K_EXPERIMENT "hopper"
#include "split_k_experiment.h"
static SplitKExperiment split_k;
#endif

#include <cuda_runtime.h>
#define BOTH __host__ __device__
#ifdef FP16
#include <cuda_fp16.h>
typedef __half real;
#define LOSS_SCALE 256.f
#else
typedef float real;
#endif

#ifndef LOSS_SCALE
#define LOSS_SCALE 1.f
#endif

enum { T = 3, F = 4, SKIP = 5, A = 10, MAXOPS = 4096 };
typedef struct {
    int side, patch, d, depth, heads, layers, ph, dh, mlp, proj, dirs, published;
} Shape;
#ifdef FP16
static bool fast_attn;
#endif
static Shape tiny = {32,8,32,2,4,2,2,16,64,64,64,0};
static Shape clean = {224,14,192,12,3,6,16,64,2048,2048,1024,0};

typedef enum { INPUT, EMBED, LINEAR, LN, BN, GELU, SILU, ATTN, CLS, ADD, HISTORY,
               MODULATE, GATE } Kind;
typedef enum { UNIFORM, ZERO, ONE, NORMAL } Init;

typedef struct Node {
    Kind kind;
    struct Node *a, *b, *c;
    int rows, dim, aux, heads, drop, bias, add, fused, fp32_out;
    size_t off, extra, par, run, grad;
    float eps;
    real *x, *g, *cache;
    float *stats;
} Node;
typedef struct { size_t n; Init init; float scale; } Part;
typedef struct {
    Shape s;
    int batch, n, np;
    Node nodes[MAXOPS], *pixels, *actions, *z, *pred;
    Part parts[2*MAXOPS];
    size_t weights, pad_at, activations, gradients, scratch, stats, buffers;
    float *w, *dw, *m, *v, *bn, *aux, *metrics, *dirs, *projected, *dproj;
    real *arena, *grads, *work, *wp;
    uint8_t *rgb;
    float *act;
    int src;
    unsigned *rng;
    uint8_t *resident;
    unsigned *starts;
    float dropout;
} Model;

static void require(int ok, const char *why) {
    if (!ok) { fprintf(stderr, "lewm: %s\n", why); exit(1); }
}
static size_t larger(size_t a, size_t b) { return a > b ? a : b; }
static size_t align_count(size_t n) { return (n + 127) & ~(size_t)127; }
static size_t count(const Node *o) { return (size_t)o->rows * o->dim; }
static BOTH inline uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
static BOTH inline float uniform01(uint32_t x) {
    return ((mix(x) >> 9) + 0.5f) * (1.0f / 8388608.0f);
}
static BOTH inline float gaussian(uint32_t seed, uint32_t i) {
    return sqrtf(-2.f * logf(uniform01(seed + 2*i))) *
           cosf(6.28318530718f * uniform01(seed + 2*i+1));
}
static BOTH inline float mask(float rate, uint32_t seed, uint32_t i) {
    return rate == 0 ? 1.f : (uniform01(seed + i) >= rate ? 1.f/(1.f-rate) : 0.f);
}
// Index one patch in the same [channel,y,x] order as the Conv2d weights.
static BOTH inline float pixel(const uint8_t *image, int src, int dst, int patch, int i) {
    int k = i / (3*patch*patch), c = i / (patch*patch) % 3;
    int y = k / (dst/patch)*patch + i/patch%patch, x = k % (dst/patch)*patch + i%patch;
    float p;
    if (src == dst) p = image[(y*src+x)*3+c];
    else {
        float fy = fmaxf(0, (y+.5f)*src/dst-.5f), fx = fmaxf(0, (x+.5f)*src/dst-.5f);
        int y0 = (int)fy, x0 = (int)fx, y1 = y0+(y0+1<src), x1 = x0+(x0+1<src);
        fy -= y0; fx -= x0;
        float a = image[(y0*src+x0)*3+c]*(1-fx) + image[(y0*src+x1)*3+c]*fx;
        float b = image[(y1*src+x0)*3+c]*(1-fx) + image[(y1*src+x1)*3+c]*fx;
        p = a*(1-fy) + b*fy;
    }
    float mu = c==0 ? .485f : c==1 ? .456f : .406f;
    float sd = c==0 ? .229f : c==1 ? .224f : .225f;
    return (p*(1.f/255.f)-mu)/sd;
}

static size_t param(Model *m, size_t n, Init init, float scale) {
    require(m->np < 2*MAXOPS, "too many parameter arrays");
    Part *p = m->parts + m->np++;
    p->n = n; p->init = init; p->scale = scale;
    m->weights += n;
    return m->weights - n;
}
static Node *node(Model *m, Kind op, Node *a, int rows, int d) {
    require(m->n < MAXOPS, "model exceeds graph capacity");
    Node *x = m->nodes + m->n++;
    x->kind = op; x->a = a; x->rows = rows; x->dim = d;
    x->off = m->activations;
    m->activations += align_count(count(x));
    return x;
}
static Node *unary(Model *m, Kind op, Node *a) { return node(m,op,a,a->rows,a->dim); }
static size_t affine(Model *m, int in, int out, int bias, int zero) {
    float scale = 1.f/sqrtf((float)in);
    size_t off = param(m,(size_t)in*out,zero ? ZERO : UNIFORM,scale);
    if (bias) param(m,out,zero ? ZERO : UNIFORM,scale);
    return off;
}
static Node *linear(Model *m, Node *a, int d, int bias, int drop) {
    Node *o = node(m,LINEAR,a,a->rows,d);
    o->par = affine(m,a->dim,d,bias,0); o->drop = drop; o->bias = bias;
    return o;
}
static Node *norm(Model *m, Node *a, float eps, int affine_norm, int batch) {
    Node *o = unary(m,batch ? BN : LN,a);
    o->eps = eps; o->bias = affine_norm;
    if (affine_norm) {
        o->par = param(m,o->dim,ONE,1);
        param(m,o->dim,ZERO,0);
    }
    o->extra = m->stats;
    m->stats += 2*(batch ? o->dim : o->rows);
    if (batch) { o->run = m->buffers; m->buffers += 2*o->dim; }
    return o;
}
static Node *attention(Model *m, Node *qkv, int heads, int len, int causal, int last) {
    int rows = last ? qkv->rows/len : qkv->rows;
    Node *o = node(m,ATTN,qkv,rows,qkv->dim/3);
    o->aux = len; o->heads = heads; o->drop = causal;
    o->extra = m->activations;
    // Pad the pitch, never the number of keys participating in softmax.
    size_t scores = causal ? 0 : (size_t)heads*rows*((len+7)&~7);
#ifdef FP16
    if (fast_attn && len==257 && !last && o->dim/heads==64) {
        m->activations+=align_count(6ULL*heads*rows);
        return o;
    }
#endif
    m->activations += align_count(scores);
    m->scratch = larger(m->scratch, scores);
    return o;
}
static Node *add(Model *m, Node *a, Node *b) {
    Node *x = unary(m,ADD,a); x->b = b; return x;
}
static Node *project(Model *m, Node *a) {
    Node *x = linear(m,a,m->s.proj,1,0);
    // Keep the projection in FP32 until BatchNorm has subtracted the
    // feature mean. Rounding twice before centering loses small differences.
    x->fp32_out=1;
    if (sizeof(real)==2) m->activations+=align_count(count(x));
    x = norm(m,x,1e-5f,1,1);
    return linear(m,unary(m,GELU,x),m->s.d,1,0);
}
static Node *modulate(Model *m, Node *x, Node *ada, int offset) {
    Node *y = unary(m,MODULATE,norm(m,x,1e-6f,0,0));
    y->b = ada; y->aux = offset;
    return norm(m,y,1e-5f,1,0);
}
static Node *gate(Model *m, Node *x, Node *y, Node *ada, int offset) {
    Node *z = unary(m,GATE,x); z->b = y; z->c = ada; z->aux = offset; return z;
}

// Assign reverse-pass storage by lifetime. Only residuals, targets and the
// action conditioning path need accumulation. No activation-sized gradient clear.
static void plan_gradients(Model *m) {
    size_t slot[MAXOPS], cap[MAXOPS], top = 0;
    int refs[MAXOPS] = {0}, where[MAXOPS] = {0}, used = 0;
    for (int i = m->n; i >= 0; --i) {
        Node *o = i == m->n ? NULL : m->nodes+i;
        Node *inputs[] = {o ? o->a : m->pred, o ? o->b : m->z, o ? o->c : NULL};
        for (int j=0; j<3; j++) {
            Node *x = inputs[j];
            if (!x || x->kind==INPUT) continue;
            if (where[x-m->nodes]) {
                if (j==0) o->add = 1;
                else require(o->kind==GATE || o->kind==MODULATE, "unexpected shared input");
                continue;
            }
            // d(a+b) is read by the output projection first, then accumulated
            // into the residual by LayerNorm. Both can share the incoming gradient.
            if (o && o->kind==ADD) {
                int shared=where[i]-1;
                require(shared>=0 && !o->b->drop, "invalid residual gradient alias");
                refs[shared]++;
                where[x-m->nodes]=shared+1;
                x->grad=slot[shared];
                continue;
            }
            size_t want = align_count(count(x));
            int best = -1;
            for (int s=0; s<used; s++)
                if (!refs[s] && cap[s]>=want && (best<0 || cap[s]<cap[best])) best=s;
            if (best<0) {
                best=used++; slot[best]=top; cap[best]=want; top+=want;
            }
            refs[best]=1; where[x-m->nodes]=best+1; x->grad=slot[best];
        }
        if (o && o->kind!=INPUT) {
            require(where[i]>0, "orphan activation");
            --refs[where[i]-1];
        }
    }
    m->gradients=top;
}

static void build(Model *m, Shape s, int batch) {
    int d=s.d, n=1+(s.side/s.patch)*(s.side/s.patch), frames=batch*F;
    int k=3*s.patch*s.patch;
    float eps=s.published ? 1e-12f : 1e-5f;
    m->s=s; m->batch=batch;
    m->pixels=node(m,INPUT,NULL,frames*(n-1),k);
    m->actions=node(m,INPUT,NULL,batch*T,A);
    size_t cls=param(m,d,NORMAL,.02f);
    param(m,(size_t)n*d,NORMAL,.02f);
    Node *x=node(m,EMBED,linear(m,m->pixels,d,1,0),frames*n,d);
    x->par=cls; x->aux=n;
    for (int l=0; l<s.depth; l++) {
        int last=l==s.depth-1;
        Node *qkv=linear(m,norm(m,x,eps,1,0),3*d,1,0);
        Node *h=attention(m,qkv,s.heads,n,0,last);
        // Only CLS reaches the projector. All keys and values still receive gradients.
        if (last) { x=node(m,CLS,x,frames,d); x->aux=n; }
        x=add(m,x,linear(m,h,d,1,0));
        h=linear(m,norm(m,x,eps,1,0),4*d,1,0);
        x=add(m,x,linear(m,unary(m,GELU,h),d,1,0));
    }
    m->z=project(m,norm(m,x,eps,1,0));
    Node *a=m->actions;
    if (s.published) a=linear(m,a,A,1,0);
    // The 10x10 action embedding and its bias displace later weights by 110
    // elements. Align only the FP16 compute copy. Master weights and files stay dense.
    m->pad_at=m->weights;
    a=linear(m,a,s.published ? 4*d : d,1,0);
    a=linear(m,unary(m,SILU,a),d,1,0);
    Node *cond=unary(m,SILU,a);
    x=node(m,HISTORY,m->z,batch*T,d); x->par=param(m,T*d,NORMAL,.02f);
    for (int l=0; l<s.layers; l++) {
        Node *ada=node(m,LINEAR,cond,batch*T,6*d);
        ada->bias=1;
        Node *h=modulate(m,x,ada,0);
        h=linear(m,h,3*s.ph*s.dh,0,0);
        h=attention(m,h,s.ph,T,1,0);
        x=gate(m,x,linear(m,h,d,1,1),ada,2);
        h=linear(m,modulate(m,x,ada,3),s.mlp,1,0);
        h=unary(m,GELU,h); h->drop=1;  // MLP dropout follows the nonlinearity.
        h=linear(m,h,d,1,1);
        x=gate(m,x,h,ada,5);
        ada->par=affine(m,d,6*d,1,1);
    }
    m->pred=project(m,norm(m,x,1e-5f,1,0));
    // Fuse encoder linear biases into their single elementwise consumer.
    for (int i=0;i<m->n;i++) {
        Node *o=m->nodes+i;
        Node *src=o->kind==ADD?o->b:o->kind==GELU?o->a:NULL;
        if (src && src->kind==LINEAR && src->bias && !src->drop) {
            src->fused=o->fused=1;
            o->par=src->par+(size_t)src->dim*src->a->dim;
        }
    }
    plan_gradients(m);
    m->scratch=larger(m->scratch,(size_t)batch*T*s.mlp);
    m->scratch=larger(m->scratch,(size_t)frames*d*2);
}
#ifdef USE_CUBLAS
#include <cublas_v2.h>
static cublasHandle_t handle;
#define BLAS(call) do { cublasStatus_t status_=(call); if(status_!=CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr,"%s:%d cuBLAS error %d\n",__FILE__,__LINE__,(int)status_); exit(1); } } while(0)
#endif
#define GPU(call) do { cudaError_t status_=(call); if(status_!=cudaSuccess) { \
    fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(status_)); exit(1); } } while(0)

static const char *backend =
#ifdef HOPPER
    "cuda-hopper-fp16";
#elif !defined(USE_CUBLAS) && defined(FP16)
    "cuda-native-fp16";
#elif !defined(USE_CUBLAS)
    "cuda-native";
#elif defined(FP16)
    "cuda-fp16";
#elif defined(TF32)
    "cuda-tf32";
#else
    "cuda-fp32";
#endif
static cudaStream_t stream;
static cudaGraphExec_t graph;
static int launches;
static bool graphs;
// Collect an event trace outside graph capture on the second training step.
static cudaEvent_t events[4*MAXOPS+8];
static int phases[4*MAXOPS+8], event_count;
static bool profiling;
static void mark(int id) {
    if (!profiling) return;
    phases[event_count]=id;
    GPU(cudaEventCreate(&events[event_count]));
    GPU(cudaEventRecord(events[event_count++],stream));
}
static void report_events() {
    float sums[20]={};
    const char *names[]={"inputs","embed","linear","ln","bn","gelu","silu","attn","cls",
                         "add","history","modulate","gate","loss","bias","wgrad","dgrad","norm_params"};
    GPU(cudaEventSynchronize(events[event_count-1]));
    for (int i=1;i<event_count;i++) {
        float ms;
        GPU(cudaEventElapsedTime(&ms,events[i-1],events[i]));
        sums[phases[i]]+=ms;
    }
    for (int i=0;i<event_count;i++) GPU(cudaEventDestroy(events[i]));
    printf("profile_ms");
    for (int i=0;i<18;i++) printf(" %s=%.3f",names[i],sums[i]);
    puts("");
    profiling=false;
}
static const int THREADS=256;
static int blocks(size_t size) { return (int)((size+THREADS-1)/THREADS); }
static void *allocate(size_t bytes) {
    void *p=NULL;
    GPU(cudaMalloc(&p,bytes));
    GPU(cudaMemset(p,0,bytes));
    return p;
}
static void release(void *p) { GPU(cudaFree(p)); }
static void upload(void *p, const void *q, size_t n) {
    GPU(cudaMemcpy(p,q,n,cudaMemcpyHostToDevice));
}
static void download(void *p, const void *q, size_t n) {
    GPU(cudaMemcpy(p,q,n,cudaMemcpyDeviceToHost));
}
static void sync_device() { GPU(cudaDeviceSynchronize()); }

template<class U,class V>
__global__ void cast_kernel(V *out, const U *in, size_t n) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=(float)in[i];
}
static void setup(Model *m) {
    // The blocking stream preserves ordering with synchronous copies on stream 0.
    GPU(cudaStreamCreate(&stream));
    graphs=getenv("LEWM_NO_GRAPH")==NULL;
#ifdef USE_CUBLAS
    BLAS(cublasCreate(&handle));
    BLAS(cublasSetStream(handle,stream));
#endif
#ifdef FP16
    m->wp=(real *)allocate(sizeof(real)*(m->weights+7));
#else
    m->wp=m->w;
#endif
    cudaDeviceProp prop;
    int dev;
    GPU(cudaGetDevice(&dev)); GPU(cudaGetDeviceProperties(&prop,dev));
    printf("gpu=%s sm=%d%d graph=%d\n",prop.name,prop.major,prop.minor,(int)graphs);
}
static void finish(Model *m) {
    sync_device();
    if (graph) GPU(cudaGraphExecDestroy(graph));
    if (m->resident) { release(m->resident); release(m->starts); }
#ifdef USE_CUBLAS
    BLAS(cublasDestroy(handle));
#endif
#ifdef FP16
    release(m->wp);
#endif
    GPU(cudaStreamDestroy(stream));
}
static void run_device(Model *m, int training, void (*compute)(Model *,int)) {
#ifdef FP16
    if (!launches) {
        size_t n=m->pad_at, tail=m->weights-n;
        cast_kernel<<<blocks(n),THREADS,0,stream>>>(m->wp,m->w,n);
        cast_kernel<<<blocks(tail),THREADS,0,stream>>>(m->wp+n+((-n)&7),m->w+n,tail);
    }
#endif
    if (training && launches==1 && getenv("LEWM_PROFILE")) {
        profiling=true; mark(0); compute(m,1); report_events();
    } else if (!training || !graphs || !launches) {
        compute(m,training);
    } else {
        if (!graph) {
            cudaGraph_t capture;
            GPU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            compute(m,1);
            GPU(cudaStreamEndCapture(stream,&capture));
            GPU(cudaGraphInstantiate(&graph,capture,0));
            GPU(cudaGraphDestroy(capture));
        }
        GPU(cudaGraphLaunch(graph,stream));
    }
    launches++;
    GPU(cudaGetLastError());
}

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int d=16;d;d/=2) val+=__shfl_xor_sync(0xffffffff,val,d);
    return val;
}
__device__ __forceinline__ float reduce(float val) {
    __shared__ float buf[32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    val=warp_sum(val);
    if (!lane) buf[warp]=val;
    __syncthreads();
    val=lane<blockDim.x/32?buf[lane]:0.f;
    __syncthreads();
    return warp_sum(val);
}

#ifndef USE_CUBLAS
// 32x32 output tile, four accumulators per thread. Handles padded leading
// dimensions and strided heads without transposes or global workspace.
template<class U,class V, bool TA, bool TB>
__global__ void tile_mm(const U *a, const U *b, V *c, int r, int d, int k, int sa, int sb, int sc,
                        size_t ba, size_t bb, size_t bc, float alpha, int add) {
    __shared__ float as[32][33], bs[32][33];
    int x=threadIdx.x,y=threadIdx.y, row=blockIdx.y*32, col=blockIdx.x*32;
    a+=blockIdx.z*ba; b+=blockIdx.z*bb; c+=blockIdx.z*bc;
    float acc[2][2]={};
    for (int z=0;z<k;z+=32) {
        #pragma unroll
        for (int u=0;u<2;u++) for (int v=0;v<2;v++) {
            int i=y+16*u, j=x+16*v;
            int ai=TA?j:i, aj=TA?i:j, bi=TB?j:i, bj=TB?i:j;
            as[ai][aj]=(row+ai<r && z+aj<k)?
                (float)a[TA?(size_t)(z+aj)*sa+row+ai:(size_t)(row+ai)*sa+z+aj]:0.f;
            bs[bi][bj]=(z+bi<k && col+bj<d)?
                (float)b[TB?(size_t)(col+bj)*sb+z+bi:(size_t)(z+bi)*sb+col+bj]:0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int l=0;l<32;l++)
            for (int i=0;i<2;i++) for (int j=0;j<2;j++)
                acc[i][j]+=as[y+16*i][l]*bs[l][x+16*j];
        __syncthreads();
    }
    for (int i=0;i<2;i++) for (int j=0;j<2;j++) {
        int u=row+y+16*i, v=col+x+16*j;
        size_t dest=(size_t)u*sc+v;
        if (u<r && v<d) c[dest]=alpha*acc[i][j]+(add?(float)c[dest]:0.f);
    }
}
#endif

#ifdef FP16
__device__ __forceinline__ unsigned pair16(float x,float y) {
    __half2 h=__floats2half2_rn(x,y);
    __half2_raw bits=h;
    return (unsigned)bits.x | ((unsigned)bits.y<<16);
}
__device__ __forceinline__ void mma16(uint4 a, unsigned b0, unsigned b1, float *s) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
template<bool TRANSPOSE>
__device__ __forceinline__ uint4 load_tile(const real *ptr) {
    uint4 b;
    unsigned address=(unsigned)__cvta_generic_to_shared(ptr);
    if (TRANSPOSE) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "r"(address));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "r"(address));
    }
    return b;
}
#endif

#if !defined(USE_CUBLAS) && defined(FP16)
#include <type_traits>

// The CUDA-only build uses MMA for dense layers. A block accumulates a
// 128x64 tile (64x64 for dW) in four warps. Split the long token reduction on dW so narrow
// projections still have enough blocks for the device.
template<int WIDTH,int ELEMS,bool FULL>
__device__ __forceinline__ void stage_panel(real *dst,const real *src,int row,int col,
                                            int rows,int cols,int stride) {
    // Copy directly into the next shared panel, zero-filling edge tiles.
    if constexpr (FULL) {
        #pragma unroll
        for (int i=threadIdx.x*8;i<ELEMS;i+=128*8) {
            int r=i/WIDTH, c=i%WIDTH;
            unsigned dest=(unsigned)__cvta_generic_to_shared(dst+r*(WIDTH+8)+c);
            const real *from=src+(size_t)(row+r)*stride+col+c;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(dest),"l"(from):"memory");
        }
    } else if (!(stride%8) && !(uintptr_t(src)%16)) {
        #pragma unroll
        for (int i=threadIdx.x*8;i<ELEMS;i+=128*8) {
            int r=i/WIDTH, c=i%WIDTH;
            int bytes=(row+r<rows && col+c<cols)?16:0;
            unsigned dest=(unsigned)__cvta_generic_to_shared(dst+r*(WIDTH+8)+c);
            const real *from=bytes?src+(size_t)(row+r)*stride+col+c:src;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(dest),"l"(from),"r"(bytes):"memory");
        }
    } else {
        #pragma unroll
        for (int i=threadIdx.x*4;i<ELEMS;i+=128*4) {
            int r=i/WIDTH, c=i%WIDTH;
            int bytes=(row+r<rows && col+c<cols)?8:0;
            unsigned dest=(unsigned)__cvta_generic_to_shared(dst+r*(WIDTH+8)+c);
            const real *from=bytes?src+(size_t)(row+r)*stride+col+c:src;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::
                         "r"(dest),"l"(from),"r"(bytes):"memory");
        }
    }
}
template<bool TA,bool TB,bool FULL,class V>
__global__ void tensor_mm(const real *a,const real *b,V *c,int r,int d,int k,int sa,int sb,
                          float alpha,int add) {
    constexpr int M=TA?64:128, H=M/32;
    constexpr int wa=TA?M:32, wb=TB?32:64, la=wa+8, lb=wb+8;
    __shared__ __align__(32) real panel[2][M*40+3072];
    int row=blockIdx.y*M, col=blockIdx.x*64;
    int wr=threadIdx.x/64*(M/2), wc=(threadIdx.x/32%2)*32;
    int lane=threadIdx.x%32;
    float acc[H][16]={};
    int first=blockIdx.z*32, step=gridDim.z*32, ib=0;
    stage_panel<wa,M*32,FULL>(panel[0],a,TA?first:row,TA?row:first,TA?k:r,TA?r:k,sa);
    stage_panel<wb,2048,FULL>(panel[0]+M*40,b,TB?col:first,TB?first:col,TB?d:k,TB?k:d,sb);
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int z=first;z<k;z+=step,ib^=1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (z+step<k) {
            int next=z+step;
            stage_panel<wa,M*32,FULL>(panel[ib^1],a,TA?next:row,TA?row:next,TA?k:r,TA?r:k,sa);
            stage_panel<wb,2048,FULL>(panel[ib^1]+M*40,b,TB?col:next,TB?next:col,TB?d:k,TB?k:d,sb);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        const real *as=panel[ib], *bs=panel[ib]+M*40;
        #pragma unroll
        for (int t=0;t<32;t+=16) {
            uint4 x[H], y[2];
            int u=lane%16,v=lane/16*8;
            #pragma unroll
            for (int j=0;j<H;j++) {
                int i0=wr+j*16, j0=wc+j*16;
                x[j]=load_tile<TA>(as+(TA?(t+u)*la+i0+v:(i0+u)*la+t+v));
                if (TA) x[j]=make_uint4(x[j].x,x[j].z,x[j].y,x[j].w);
                if (j<2) y[j]=load_tile<!TB>(bs+(TB?(j0+u)*lb+t+v:(t+u)*lb+j0+v));
            }
            #pragma unroll
            for (int i=0;i<H;i++) for (int j=0;j<2;j++) {
                uint4 z=y[j];
                mma16(x[i],z.x,TB?z.z:z.y,acc[i]+8*j);
                mma16(x[i],TB?z.y:z.z,z.w,acc[i]+8*j+4);
            }
        }
    }
    if constexpr (FULL && !TA && sizeof(V)==2) {
        if (!add) {
            // Reuse a completed input panel to gather each warp's 64x32
            // result into aligned 16-byte writes.
            __syncthreads();
            real *tile=(real *)panel+threadIdx.x/32*64*40;
            #pragma unroll
            for (int i=0;i<4;i++) for (int j=0;j<4;j++) for (int l=0;l<2;l++) {
                int offset=(16*i+lane/4+8*l)*40+lane%4*2+8*j;
                *(unsigned *)(tile+offset)=pair16(alpha*acc[i][4*j+l*2],alpha*acc[i][4*j+l*2+1]);
            }
            __syncwarp();
            #pragma unroll
            for (int i=0;i<8;i++) {
                int y=i*8+lane/4, x=lane%4*8;
                *(uint4 *)(c+(size_t)(row+wr+y)*d+col+wc+x)=*(uint4 *)(tile+y*40+x);
            }
            return;
        }
    }
    // Store pairs straight from the MMA registers, bypassing shared memory.
    #pragma unroll
    for (int i=0;i<H;i++) for (int j=0;j<4;j++) for (int l=0;l<2;l++) {
        int u=row+wr+i*16+lane/4+l*8, v=col+wc+j*8+lane%4*2;
        if (!FULL && (u>=r || v>=d)) continue;
        size_t pos=(size_t)u*d+v;
        float x=alpha*acc[i][4*j+l*2], y=alpha*acc[i][4*j+l*2+1];
        if constexpr (std::is_same<V,float>::value) {
            if (gridDim.z>1) { atomicAdd(c+pos,x); atomicAdd(c+pos+1,y); continue; }
            if (add) { x+=c[pos]; y+=c[pos+1]; }
            *(float2 *)(c+pos)=make_float2(x,y);
        } else {
            if (add) { x+=(float)c[pos]; y+=(float)c[pos+1]; }
            *(unsigned *)(c+pos)=pair16(x,y);
        }
    }
}

#ifdef HOPPER
// Hopper. Each warp group computes 64x192, a complete output row tile
// for the 192-wide encoder. TMA streams four swizzled 64x64 boxes per K step.
#include <cudaTypedefs.h>
static constexpr int HSTAGES=2, HBYTES=4*64*64*sizeof(real), HSMEM=HSTAGES*(HBYTES+8)+1024;
static CUtensorMap matrix_map(const real *x,int rows,int stride) {
    static void *entry=nullptr;
    if (!entry) {
        cudaDriverEntryPointQueryResult status;
#if CUDART_VERSION >= 13000
        GPU(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&status));
#else
        GPU(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&entry,cudaEnableDefault,&status));
#endif
        require(entry!=nullptr,"TMA needs cuTensorMapEncodeTiled");
    }
    auto encode=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    cuuint64_t size[]={(unsigned)stride,(unsigned)rows}, pitch[]={stride*sizeof(real)};
    cuuint32_t box[]={64,64}, step[]={1,1};
    CUtensorMap map;
    require(encode(&map,CU_TENSOR_MAP_DATA_TYPE_FLOAT16,2,const_cast<real *>(x),size,pitch,box,step,
                   CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS,
            "TMA matrix map failed");
    return map;
}
__device__ __forceinline__ void tma_load(unsigned dst,const CUtensorMap *map,int x,int y,unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::
                 "r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar):"memory");
}
template<bool TA,bool TB>
__device__ __forceinline__ void stage_matrix(unsigned dst,unsigned bar,const CUtensorMap *a,
                                             const CUtensorMap *b,int row,int col,int k) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                 "r"(bar),"n"(HBYTES):"memory");
    tma_load(dst,a,TA?row:k,TA?k:row,bar);
    #pragma unroll
    for (int j=0;j<3;j++)
        tma_load(dst+8192*(j+1),b,TB?k:col+j*64,TB?col+j*64:k,bar);
}
__device__ __forceinline__ unsigned long long matrix_desc(unsigned addr,bool trans,int i) {
    // All offsets are in 16-byte units. A transposed K step advances 16 rows.
    return (1ull<<62) | (64ull<<32) | ((trans?512ull:1ull)<<16) |
           ((addr+i*(trans?2048:32))>>4);
}
template<bool TA,bool TB>
__device__ __forceinline__ void group_mma(float *f,unsigned panel,int i) {
    auto a=matrix_desc(panel,TA,i), b=matrix_desc(panel+8192,!TB,i);
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
                 "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
                 "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
                 "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
                 "}, %96, %97, p, 1, 1, %98, %99; }"
                 : "+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3]),"+f"(f[4]),"+f"(f[5]),
                   "+f"(f[6]),"+f"(f[7]),"+f"(f[8]),"+f"(f[9]),"+f"(f[10]),"+f"(f[11]),
                   "+f"(f[12]),"+f"(f[13]),"+f"(f[14]),"+f"(f[15]),"+f"(f[16]),"+f"(f[17]),
                   "+f"(f[18]),"+f"(f[19]),"+f"(f[20]),"+f"(f[21]),"+f"(f[22]),"+f"(f[23]),
                   "+f"(f[24]),"+f"(f[25]),"+f"(f[26]),"+f"(f[27]),"+f"(f[28]),"+f"(f[29]),
                   "+f"(f[30]),"+f"(f[31]),"+f"(f[32]),"+f"(f[33]),"+f"(f[34]),"+f"(f[35]),
                   "+f"(f[36]),"+f"(f[37]),"+f"(f[38]),"+f"(f[39]),"+f"(f[40]),"+f"(f[41]),
                   "+f"(f[42]),"+f"(f[43]),"+f"(f[44]),"+f"(f[45]),"+f"(f[46]),"+f"(f[47]),
                   "+f"(f[48]),"+f"(f[49]),"+f"(f[50]),"+f"(f[51]),"+f"(f[52]),"+f"(f[53]),
                   "+f"(f[54]),"+f"(f[55]),"+f"(f[56]),"+f"(f[57]),"+f"(f[58]),"+f"(f[59]),
                   "+f"(f[60]),"+f"(f[61]),"+f"(f[62]),"+f"(f[63]),"+f"(f[64]),"+f"(f[65]),
                   "+f"(f[66]),"+f"(f[67]),"+f"(f[68]),"+f"(f[69]),"+f"(f[70]),"+f"(f[71]),
                   "+f"(f[72]),"+f"(f[73]),"+f"(f[74]),"+f"(f[75]),"+f"(f[76]),"+f"(f[77]),
                   "+f"(f[78]),"+f"(f[79]),"+f"(f[80]),"+f"(f[81]),"+f"(f[82]),"+f"(f[83]),
                   "+f"(f[84]),"+f"(f[85]),"+f"(f[86]),"+f"(f[87]),"+f"(f[88]),"+f"(f[89]),
                   "+f"(f[90]),"+f"(f[91]),"+f"(f[92]),"+f"(f[93]),"+f"(f[94]),"+f"(f[95])
                 : "l"(a),"l"(b),"n"(int(TA)),"n"(int(!TB)) : "memory");
}
template<bool TA,bool TB,class V>
__global__ void hopper_mm(const __grid_constant__ CUtensorMap a,const __grid_constant__ CUtensorMap b,
                          V *c,int rows,int d,int k,const float *bias) {
    extern __shared__ __align__(16) unsigned char storage[];
    unsigned sm=(__cvta_generic_to_shared(storage)+1023)&~1023u, bars=sm+HSTAGES*HBYTES;
    int row=blockIdx.y*64, col=blockIdx.x*192;
    int first=blockIdx.z*64, step=gridDim.z*64;
    if (!threadIdx.x) {
        #pragma unroll
        for (int j=0;j<HSTAGES;j++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bars+j*8):"memory");
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        #pragma unroll
        for (int j=0;j<HSTAGES;j++)
            if (first+j*step<k)
                stage_matrix<TA,TB>(sm+j*HBYTES,bars+j*8,&a,&b,row,col,first+j*step);
    }
    __syncthreads();
    float f[96]={};
    #pragma unroll
    for (int i=0;i<96;i++) asm volatile("" : "+f"(f[i]));
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
    // A barrier flips phase on each completed load. Reuse its panel
    // only after every warp has retired the corresponding MMA group.
    int stage=0, phase=0;
    for (int z=first;z<k;z+=step) {
        unsigned panel=sm+stage*HBYTES, bar=bars+stage*8;
        int ready;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                         "selp.b32 %0, 1, 0, p; }":"=r"(ready):"r"(bar),"r"(phase):"memory");
        } while (!ready);
        #pragma unroll
        for (int i=0;i<4;i++) group_mma<TA,TB>(f,panel,i);
        asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;":::"memory");
        if (z+HSTAGES*step<k) {
            __syncthreads();
            if (!threadIdx.x) stage_matrix<TA,TB>(panel,bar,&a,&b,row,col,z+HSTAGES*step);
        }
        if (++stage==HSTAGES) { stage=0; phase^=1; }
    }
    // Each warp gathers its fragment into vectors so the output writes
    // cover full memory sectors. Reuse shared storage after TMA is finished.
    if constexpr (std::is_same<V,float>::value) {
        row+=threadIdx.x/32*16+threadIdx.x%32/4;
        col+=threadIdx.x%4*2;
        #pragma unroll
        for (int j=0;j<24;j++) for (int h=0;h<2;h++) {
            size_t pos=(size_t)(row+8*h)*d+col+8*j;
            float x=f[4*j+2*h], y=f[4*j+2*h+1];
            if (gridDim.z>1) { atomicAdd(c+pos,x); atomicAdd(c+pos+1,y); }
            else *(float2 *)(c+pos)=make_float2(x,y);
        }
    } else {
        __syncthreads();
        real *tile=(real *)storage+threadIdx.x/32*16*200;
        row+=threadIdx.x/32*16;
        int lane=threadIdx.x%32;
        #pragma unroll
        for (int j=0;j<24;j++) for (int h=0;h<2;h++) {
            int u=(lane/4+8*h)*200+lane%4*2+8*j;
            float x=f[4*j+2*h], y=f[4*j+2*h+1];
            if (TB && bias) {
                int i=col+lane%4*2+8*j;
                x=(float)(real)x+bias[i];
                y=(float)(real)y+bias[i+1];
            }
            *(unsigned *)(tile+u)=pair16(x,y);
        }
        __syncwarp();
        #pragma unroll
        for (int j=0;j<12;j++) {
            int r=j/3*4+lane/8, x=j%3*64+lane%8*8;
            if (row+r<rows)
                *(uint4 *)(c+(size_t)(row+r)*d+col+x)=*(uint4 *)(tile+r*200+x);
        }
    }
}
static void setup_hopper() {
    GPU(cudaFuncSetAttribute(hopper_mm<false,true,real>,cudaFuncAttributeMaxDynamicSharedMemorySize,HSMEM));
    GPU(cudaFuncSetAttribute(hopper_mm<false,false,real>,cudaFuncAttributeMaxDynamicSharedMemorySize,HSMEM));
    GPU(cudaFuncSetAttribute(hopper_mm<true,false,float>,cudaFuncAttributeMaxDynamicSharedMemorySize,HSMEM));
}
#endif
#endif

template<bool TA, bool TB, class U, class V>
static void mm(int r, int d, int k, float alpha, const U *a, int sa, const U *b, int sb, int add,
               V *c, int sc, int batches=1, size_t ba=0, size_t bb=0, size_t bc=0) {
#ifndef USE_CUBLAS
#ifdef FP16
    if constexpr (std::is_same<U,real>::value) {
        if (batches==1 && sc==d && r<=64*65535 && !(sa%4 || sb%4 || r%4 || d%4 || k%4) &&
            (uintptr_t(a)%8==0 && uintptr_t(b)%8==0)) {
            constexpr int M=TA?64:128;
            int nx=(d+63)/64, ny=(r+M-1)/M, parts=1;
            if (TA && sizeof(V)==4 && !add && k>=512) {
                parts=max(1,min(528/(nx*ny),k/256));
                if (parts>1) GPU(cudaMemsetAsync(c,0,(size_t)r*d*sizeof(float),stream));
            }
            dim3 grid(nx,ny,parts);
            if (!(k%32 || r%M || d%64 || sa%8 || sb%8 || uintptr_t(a)%16 || uintptr_t(b)%16))
                tensor_mm<TA,TB,true><<<grid,128,0,stream>>>(a,b,c,r,d,k,sa,sb,alpha,add);
            else tensor_mm<TA,TB,false><<<grid,128,0,stream>>>(a,b,c,r,d,k,sa,sb,alpha,add);
            return;
        }
    }
#endif
    tile_mm<U,V,TA,TB><<<dim3((d+31)/32,(r+31)/32,batches),dim3(16,16),0,stream>>>(
        a,b,c,r,d,k,sa,sb,sc,ba,bb,bc,alpha,add);
#else
    // Treat row-major C as C^T = B^T A^T in column-major cuBLAS.
#ifdef TF32
    const cublasComputeType_t compute_type=CUBLAS_COMPUTE_32F_FAST_TF32;
#else
    const cublasComputeType_t compute_type=CUBLAS_COMPUTE_32F;
#endif
    cudaDataType input=sizeof(U)==4?CUDA_R_32F:CUDA_R_16F;
    cudaDataType output=sizeof(V)==4?CUDA_R_32F:CUDA_R_16F;
    float beta=(float)add;
    cublasOperation_t opb=TB?CUBLAS_OP_T:CUBLAS_OP_N, opa=TA?CUBLAS_OP_T:CUBLAS_OP_N;
    if (batches==1) {
        BLAS(cublasGemmEx(handle,opb,opa,d,r,k,&alpha,b,input,sb,a,input,sa,&beta,
                          c,output,sc,compute_type,CUBLAS_GEMM_DEFAULT));
    } else {
        BLAS(cublasGemmStridedBatchedEx(handle,opb,opa,d,r,k,&alpha,b,input,sb,bb,
              a,input,sa,ba,&beta,c,output,sc,bc,batches,compute_type,CUBLAS_GEMM_DEFAULT));
    }
#endif
}

__global__ void pixel_kernel(real *dst, const uint8_t *rgb, int src, int size, int patch,
                             const unsigned *starts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=size*size*3;
    size_t f=blockIdx.y;
    if (starts) f=starts[f/F]+(f%F)*SKIP;
    if (i<n) dst[blockIdx.y*n+i]=pixel(rgb+f*3*src*src,src,size,patch,i);
}
static void prepare(Model *m) {
    pixel_kernel<<<dim3(blocks(3*m->s.side*m->s.side),m->batch*F),THREADS,0,stream>>>(
        m->pixels->x,m->resident?m->resident:m->rgb,m->src,m->s.side,m->s.patch,m->starts);
    cast_kernel<<<blocks(count(m->actions)),THREADS,0,stream>>>(m->actions->x,m->act,count(m->actions));
}

// Four-wide loads for the large encoder matrices, with a scalar path for
// odd shapes and predictor dropout. Keep the sum with the bias in FP32
// through GELU or the residual addition, then round the output once.
template<class U> struct alignas(4*sizeof(U)) Vec4 { U v[4]; };
template<Kind K,bool BACK>
__global__ void vector_kernel(real *dst, const real *src, const real *rhs,
                               const float *bias, int size, int cols) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=size) return;
    Vec4<real> a=((const Vec4<real> *)src)[i], b, result;
    if ((K==GELU && BACK) || K==ADD) b=((const Vec4<real> *)rhs)[i];
    Vec4<float> w=((const Vec4<float> *)bias)[i%cols];
    #pragma unroll
    for (int j=0;j<4;j++) {
        float x=(float)a.v[j]+w.v[j];
        if (K==GELU) {
            float cdf=.5f*(1.f+erff(.70710678118655f*x));
            result.v[j]=BACK?(float)b.v[j]*(cdf+.39894228040143f*x*__expf(-.5f*x*x)):x*cdf;
        } else if (K==ADD) result.v[j]=x+(float)b.v[j];
        else result.v[j]=x;
    }
    ((Vec4<real> *)dst)[i]=result;
}
template<bool BACK,class V>
__global__ void bias_kernel(V *x, const float *bias, int size, int d, float rate,
                            const unsigned *rng, unsigned salt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) {
        float a=(float)x[i]+(BACK?0.f:bias[i%d]);
        x[i]=a*mask(rate,*rng^salt,i);
    }
}
// Each warp accumulates adjacent channels over a strip of rows. A block
// emits only one atomic add per channel, including affine LayerNorm gradients.
template<bool NORM,bool FULL>
__global__ void column_sum(float *dw, const real *grad, const real *in, const float *stats,
                           int rows, int d) {
    __shared__ float scratch[2][8][32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, j=blockIdx.x*32+lane;
    float a=0, b=0;
    if (FULL || j<d) for (int base=blockIdx.y*64;base<rows;base+=gridDim.y*64) {
        #pragma unroll
        for (int u=0;u<8;u++) {
            int r=base+warp+8*u;
            if (!FULL && r>=rows) break;
            int i=r*d+j;
            float g=(float)grad[i];
            a+=g;
            if (NORM) b+=g*((float)in[i]-stats[r])*stats[r+rows];
        }
    }
    scratch[0][warp][lane]=a;
    if (NORM) scratch[1][warp][lane]=b;
    __syncthreads();
    if (warp==0 && j<d) {
        #pragma unroll
        for (int i=1;i<8;i++) {
            a+=scratch[0][i][lane];
            if (NORM) b+=scratch[1][i][lane];
        }
        atomicAdd(dw+(NORM?d:0)+j,a);
        if (NORM) atomicAdd(dw+j,b);
    }
}
template<bool NORM>
static void columns(float *dw, Node *o) {
    int ny=(o->rows+63)/64; if (ny>65535) ny=65535;
    GPU(cudaMemsetAsync(dw,0,(NORM?2:1)*o->dim*sizeof(float),stream));
    dim3 grid((o->dim+31)/32,ny);
    if (!(o->rows%64 || o->dim%32))
        column_sum<NORM,true><<<grid,256,0,stream>>>(dw,o->g,o->a->x,o->stats,o->rows,o->dim);
    else column_sum<NORM,false><<<grid,256,0,stream>>>(dw,o->g,o->a->x,o->stats,o->rows,o->dim);
}
// Returns whether the GEMM already applied the bias.
template<bool TA,bool TB,class V>
static bool dense_mm(int r,int d,int k,const real *a,const real *b,V *c,int add,
                     const float *bias=nullptr) {
    int sa=TA?r:k, sb=TB?k:d;
#ifdef HOPPER
    // A partial final token tile is zero-filled by TMA. It lies along M
    // for the forward and input gradients, along K for the weight gradient.
    if (!add && max(r,k)>=4096 && r<=64*65535 &&
        !((TA?r:k)%64 || d%192 || uintptr_t(a)%16 || uintptr_t(b)%16)) {
        int nx=d/192, ny=(r+63)/64;
        // Roughly two blocks per SM on H100, keeping FP32 atomics bounded.
        int parts=TA?max(1,min(264/(nx*ny),k/256)):1;
#ifdef LEWM_SPLIT_K_EXPERIMENT
        if constexpr (TA) parts=split_k.select(parts,k,64);
#endif
        if (parts>1) GPU(cudaMemsetAsync(c,0,(size_t)r*d*sizeof(float),stream));
        hopper_mm<TA,TB><<<dim3(nx,ny,parts),128,HSMEM,stream>>>(
            matrix_map(a,TA?k:r,sa),matrix_map(b,TB?d:k,sb),c,r,d,k,bias);
        return bias!=nullptr;
    }
#endif
    mm<TA,TB>(r,d,k,1,a,sa,b,sb,add,c,d);
    return false;
}
static void dense(Model *m, Node *o, int back, float rate, unsigned salt) {
    Node *a=o->a;
    int r=o->rows, k=a->dim, d=o->dim;
    real *w=m->wp+o->par;
#ifdef FP16
    if (o->par>=m->pad_at) w+=(-m->pad_at)&7;
#endif
    float *dw=m->dw+o->par;
    const float *bias=m->w+o->par+(size_t)d*k;
    if (!back) {
        if (o->fp32_out) {
            float *out=(float *)o->x;
            mm<0,1>(r,d,k,1,a->x,k,w,k,0,out,d);
            mark(LINEAR);
            bias_kernel<false><<<blocks(count(o)),THREADS,0,stream>>>(
                out,bias,count(o),d,0,m->rng,salt);
            return;
        }
        bool done=dense_mm<0,1>(r,d,k,a->x,w,o->x,0,o->bias && !o->fused && !rate?bias:nullptr);
        mark(LINEAR);
        if (o->bias && !o->fused && !done) {
            if (!rate && d%4==0 && (size_t)bias%16==0)
                vector_kernel<LINEAR,false><<<blocks(count(o)/4),THREADS,0,stream>>>(
                    o->x,o->x,NULL,bias,count(o)/4,d/4);
            else bias_kernel<false><<<blocks(count(o)),THREADS,0,stream>>>(
                o->x,bias,count(o),d,rate,m->rng,salt);
        }
    } else {
        if (rate) bias_kernel<true><<<blocks(count(o)),THREADS,0,stream>>>(
            o->g,NULL,count(o),d,rate,m->rng,salt);
        if (o->bias) columns<false>(dw+(size_t)d*k,o);
        mark(14);
        dense_mm<1,0>(d,k,r,o->g,a->x,dw,0);
        mark(15);
        if (a->kind!=INPUT) dense_mm<0,0>(r,k,d,o->g,w,a->g,o->add);
    }
}

template<int D, bool BACK>
__global__ void ln_warp(real *out, real *dx, const real *in, const real *dy,
                         const float *w, float *stats, int rows, float eps, int add) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (r>=rows) return;
    float x[D/32], g[D/32], mu=0, ss=0;
    #pragma unroll
    for (int j=0;j<D/32;j++) {
        x[j]=(float)in[r*D+j*32+lane]; mu+=x[j];
    }
    mu=BACK?stats[r]:warp_sum(mu)/D;
    #pragma unroll
    for (int j=0;j<D/32;j++) { x[j]-=mu; ss+=x[j]*x[j]; }
    float inv=BACK?stats[r+rows]:rsqrtf(warp_sum(ss)/D+eps);
    if (!BACK && !lane) { stats[r]=mu; stats[r+rows]=inv; }
    float g1=0,g2=0;
    #pragma unroll
    for (int j=0;j<D/32;j++) {
        int c=j*32+lane, i=r*D+c;
        x[j]*=inv;
        if (!BACK) out[i]=w?x[j]*w[c]+w[c+D]:x[j];
        else {
            g[j]=(float)dy[i]*(w?w[c]:1.f);
            g1+=g[j]; g2+=g[j]*x[j];
        }
    }
    if (BACK) {
        g1=warp_sum(g1)/D; g2=warp_sum(g2)/D;
        #pragma unroll
        for (int j=0;j<D/32;j++) {
            int i=r*D+j*32+lane;
            dx[i]=(add?(float)dx[i]:0.f)+inv*(g[j]-g1-x[j]*g2);
        }
    }
}

template<bool BNORM, bool BACK,class U>
__global__ void norm_block(real *out, real *dx, const U *in, const real *dy,
                            const float *w, float *dw, float *run, float *stats, int rows,
                            int d, float eps, int add, int training) {
    int r=blockIdx.x, n=BNORM?rows:d, groups=BNORM?d:rows;
    int base=BNORM?r:r*d, stride=BNORM?d:1, t=threadIdx.x;
    float mu, inv;
    if (!BACK) {
        if (BNORM && !training) { mu=run[r]; inv=rsqrtf(run[r+d]+eps); }
        else {
            float sum=0, ss=0;
            for (int j=t;j<n;j+=blockDim.x) sum+=(float)in[base+j*stride];
            mu=reduce(sum)/n;
            for (int j=t;j<n;j+=blockDim.x) {
                float x=(float)in[base+j*stride]-mu; ss+=x*x;
            }
            ss=reduce(ss); inv=rsqrtf(ss/n+eps);
            if (BNORM && !t) {
                run[r]=.9f*run[r]+.1f*mu;
                run[r+d]=.9f*run[r+d]+.1f*ss/(n-1);
            }
        }
        if (!t) { stats[r]=mu; stats[r+groups]=inv; }
        for (int j=t;j<n;j+=blockDim.x) {
            int i=base+j*stride, c=BNORM?r:j;
            float z=((float)in[i]-mu)*inv;
            out[i]=w?z*w[c]+w[c+d]:z;
        }
    } else {
        mu=stats[r]; inv=stats[r+groups];
        float s=0,sz=0;
        for (int j=t;j<n;j+=blockDim.x) {
            int i=base+j*stride;
            float z=((float)in[i]-mu)*inv;
            float g=(float)dy[i]*((!BNORM && w)?w[j]:1.f);
            s+=g; sz+=g*z;
        }
        s=reduce(s); sz=reduce(sz);
        if (BNORM && !t) { dw[r]=sz; dw[r+d]=s; }
        if (BNORM) { s*=w[r]; sz*=w[r]; }
        for (int j=t;j<n;j+=blockDim.x) {
            int i=base+j*stride, c=BNORM?r:j;
            float z=((float)in[i]-mu)*inv;
            float g=(float)dy[i]*(w?w[c]:1.f);
            dx[i]=(add?(float)dx[i]:0.f)+inv*(g-(s+z*sz)/n);
        }
    }
}
template<bool BACK>
static void launch_norm(Model *m, Node *o, int training) {
    int d=o->dim, r=o->rows;
    float *w=o->bias?m->w+o->par:NULL, *dw=m->dw+o->par;
    bool bn=o->kind==BN;
    if (BACK && !bn && w) { columns<true>(dw,o); mark(17); }
    if (!bn && (d==32 || d==192)) {
        #define WARP_NORM(N) ln_warp<N,BACK><<<(r+7)/8,256,0,stream>>>( \
            o->x,o->a->g,o->a->x,o->g,w,o->stats,r,o->eps,o->add)
        if (d==192) WARP_NORM(192); else WARP_NORM(32);
        #undef WARP_NORM
    } else {
        #define BLOCK_NORM(B,U) norm_block<B,BACK><<<B?d:r,128,0,stream>>>( \
            o->x,o->a->g,(const U *)o->a->x,o->g,w,dw,m->bn+o->run,o->stats,r,d,o->eps,o->add,training)
        if (bn) BLOCK_NORM(true,float); else BLOCK_NORM(false,real);
        #undef BLOCK_NORM
    }
}
static void normalization(Model *m, Node *o, int back, int training) {
    if (back) launch_norm<true>(m,o,training); else launch_norm<false>(m,o,training);
}

template<Kind K,bool BACK>
__global__ void pointwise(real *x, const real *dy, const real *a, real *da,
                          const real *b, real *db, const real *c, real *dc,
                          const float *w, float *dw, int size, int d, int aux) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    int r=i/d,j=i%d;
    float g=BACK?(float)dy[i]:0.f;
    if (K==EMBED) {
        int p=(1+r%aux)*d+j, patch=i-(r/aux+1)*d;
        if (!BACK) x[i]=(r%aux==0?w[j]:(float)a[patch])+w[p];
        else {
            atomicAdd(dw+p,g);
            if (r%aux==0) atomicAdd(dw+j,g); else da[patch]=g;
        }
    } else if (K==CLS) {
        int p=r*aux*d+j;
        if (!BACK) x[i]=a[p]; else da[p]=g;
    } else if (K==HISTORY) {
        int p=i+(r/T)*d;
        if (!BACK) x[i]=(float)a[p]+w[i%(T*d)];
        else { da[p]=(float)da[p]+g; atomicAdd(dw+i%(T*d),g); }
    } else if (K==ADD) {
        x[i]=(float)a[i]+((float)b[i]+w[j]);
    } else if (K==MODULATE) {
        int p=(6*r+aux)*d+j;
        if (!BACK) x[i]=(float)a[i]*(1+(float)b[p+d])+(float)b[p];
        else { da[i]=g*(1+(float)b[p+d]); db[p]=g; db[p+d]=g*(float)a[i]; }
    } else if (K==GATE) {
        int p=(6*r+aux)*d+j;
        if (!BACK) x[i]=(float)a[i]+(float)b[i]*(float)c[p];
        else { da[i]=g; db[i]=g*(float)c[p]; dc[p]=g*(float)b[i]; }
    } else if (K==GELU) {
        float v=w?(float)a[i]+w[j]:(float)a[i], z=.5f*(1+erff(.70710678118655f*v));
        if (!BACK) x[i]=v*z;
        else da[i]=g*(z+.39894228040143f*v*expf(-.5f*v*v));
    } else if (K==SILU) {
        float v=(float)a[i], z=1/(1+expf(-v));
        if (!BACK) x[i]=v*z; else da[i]=g*z*(1+v*(1-z));
    }
}
template<bool BACK>
static void element_launch(Model *m, Node *o) {
    Node *a=o->a, *b=o->b, *c=o->c;
    if (o->fused && o->dim%4==0 && o->par%4==0) {
        int n=count(o)/4;
        if (o->kind==GELU)
            vector_kernel<GELU,BACK><<<blocks(n),THREADS,0,stream>>>(
                BACK?a->g:o->x,a->x,o->g,m->w+o->par,n,o->dim/4);
        else
            vector_kernel<ADD,false><<<blocks(n),THREADS,0,stream>>>(
                o->x,b->x,a->x,m->w+o->par,n,o->dim/4);
        return;
    }
    if (BACK && (o->kind==EMBED || o->kind==HISTORY))
        GPU(cudaMemsetAsync(m->dw+o->par,0,(o->kind==EMBED?o->aux+1:T)*o->dim*sizeof(float),stream));
    if (BACK && o->kind==CLS) GPU(cudaMemsetAsync(a->g,0,count(a)*sizeof(real),stream));
    #define POINT(K) case K: pointwise<K,BACK><<<blocks(count(o)),THREADS,0,stream>>>( \
        o->x,o->g,a->x,a->g,b?b->x:NULL,b?b->g:NULL,c?c->x:NULL,c?c->g:NULL, \
        K==GELU && !o->fused?NULL:m->w+o->par,m->dw+o->par,count(o),o->dim,o->aux); break
    switch (o->kind) {
        POINT(EMBED); POINT(CLS); POINT(HISTORY); POINT(ADD);
        POINT(MODULATE); POINT(GATE); POINT(GELU); POINT(SILU);
        default: require(0,"unknown operation");
    }
    #undef POINT
}
static void element(Model *m, Node *o, int back) {
    if (back && o->kind==ADD) return; // shared by the planner
    if (back) element_launch<true>(m,o); else element_launch<false>(m,o);
}

// Three frames per predictor history. A warp keeps the causal attention and
// its backward in registers, regenerating the same dropout mask in reverse.
template<bool BACK>
__global__ void temporal(const real *qkv, real *out, real *dqkv, const real *dy, int batch,
                         int heads, int k, float rate, const unsigned *rng, unsigned salt) {
    int u=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (u>=batch*heads) return;
    int d=heads*k, base=(u/heads)*T*d, off=(u%heads)*k;
    float q[T][2], key[T][2], v[T][2], go[T][2], dk[T][2]={}, dv[T][2]={};
    #pragma unroll
    for (int i=0;i<T;i++) for (int j=0;j<2;j++) {
        int c=lane+j*32, p=(base+i*d)*3+off+c;
        q[i][j]=c<k?(float)qkv[p]:0.f;
        key[i][j]=c<k?(float)qkv[p+d]:0.f;
        v[i][j]=c<k?(float)qkv[p+2*d]:0.f;
        go[i][j]=(BACK && c<k)?(float)dy[base+i*d+off+c]:0.f;
    }
    float inv=rsqrtf((float)k);
    #pragma unroll
    for (int i=0;i<T;i++) {
        float s[T], dp[T], drop[T], mx=-INFINITY, den=0, dot=0;
        #pragma unroll
        for (int j=0;j<=i;j++) {
            s[j]=inv*warp_sum(q[i][0]*key[j][0]+q[i][1]*key[j][1]);
            mx=fmaxf(mx,s[j]);
            drop[j]=mask(rate,*rng^salt,(u*T+i)*T+j);
            if (BACK) dp[j]=drop[j]*warp_sum(go[i][0]*v[j][0]+go[i][1]*v[j][1]);
        }
        #pragma unroll
        for (int j=0;j<=i;j++) { s[j]=expf(s[j]-mx); den+=s[j]; }
        #pragma unroll
        for (int j=0;j<=i;j++) { s[j]/=den; if (BACK) dot+=s[j]*dp[j]; }
        #pragma unroll
        for (int z=0;z<2;z++) {
            float acc=0;
            #pragma unroll
            for (int j=0;j<=i;j++) {
                float p=s[j]*drop[j];
                if (!BACK) acc+=p*v[j][z];
                else {
                    float ds=inv*s[j]*(dp[j]-dot);
                    acc+=ds*key[j][z]; dk[j][z]+=ds*q[i][z]; dv[j][z]+=p*go[i][z];
                }
            }
            int c=lane+z*32;
            if (c<k) {
                if (BACK) dqkv[(base+i*d)*3+off+c]=acc;
                else out[base+i*d+off+c]=acc;
            }
        }
    }
    if (BACK) {
        #pragma unroll
        for (int i=0;i<T;i++) for (int j=0;j<2;j++) {
            int c=lane+j*32, p=(base+i*d)*3+off+c;
            if (c<k) { dqkv[p+d]=dk[i][j]; dqkv[p+2*d]=dv[i][j]; }
        }
    }
}
template<int ITEMS,bool BACK>
__global__ void softmax_kernel(real *prob, real *ds, int rows, int n) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (r>=rows) return;
    size_t off=(size_t)r*((n+7)&~7);
    float a[ITEMS], b[ITEMS], mx=-INFINITY, sum=0;
    #pragma unroll
    for (int i=0;i<ITEMS;i++) {
        int j=lane+i*32;
        a[i]=j<n?(float)prob[off+j]:(BACK?0.f:-INFINITY);
        if (BACK) { b[i]=j<n?(float)ds[off+j]:0.f; sum+=a[i]*b[i]; }
        else mx=fmaxf(mx,a[i]);
    }
    if (!BACK) {
        #pragma unroll
        for (int s=16;s;s/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,s));
        #pragma unroll
        for (int i=0;i<ITEMS;i++) { a[i]=expf(a[i]-mx); sum+=a[i]; }
    }
    sum=warp_sum(sum);
    #pragma unroll
    for (int i=0;i<ITEMS;i++) {
        int j=lane+i*32;
        if (j<n) {
            if (BACK) ds[off+j]=a[i]*(b[i]-sum);
            else prob[off+j]=a[i]/sum;
        }
    }
}
template<bool BACK>
static void softmax(real *prob, real *ds, int rows, int n) {
    #define SOFT(N) softmax_kernel<N,BACK><<<(rows+7)/8,256,0,stream>>>(prob,ds,rows,n)
    if (n<=65) SOFT(3);
    else if (n<=257) SOFT(9);
    else SOFT(33);
    #undef SOFT
}
#ifdef FP16
// Tensor-core attention for 257 CLS+patch tokens of width 64. One warp
// owns 16 outputs. Modes 0/1/2 compute O, dQ and (dK,dV) respectively.
// The reverse traversals reconstruct probabilities from row statistics;
// no quadratic score or score-gradient buffer is read or written.
static constexpr int SEQ=257, PAD=272, PITCH=(SEQ+7)&~7, LD=72;
// Only CLS queries the final layer. Cooperatively load the 257 keys
// (or values in reverse), then accumulate one dot product per thread.
template<bool BACK>
__global__ void cls_scores(const real *qkv,const real *dy,real *scores,int heads) {
    __shared__ real right[SEQ][66];
    int d=heads*64, offset=blockIdx.x%heads*64, f=blockIdx.x/heads;
    const real *q=qkv+(size_t)f*SEQ*3*d+offset;
    const real *left=BACK?dy+f*d+offset:q;
    for (int i=threadIdx.x;i<SEQ*32;i+=blockDim.x) {
        int r=i/32, c=2*(i%32);
        *(unsigned *)(right[r]+c)=*(const unsigned *)(q+(3*r+(BACK?2:1))*d+c);
    }
    __syncthreads();
    for (int t=threadIdx.x;t<SEQ;t+=blockDim.x) {
        float s=0;
        #pragma unroll
        for (int i=0;i<64;i++) s+=(float)left[i]*(float)right[t][i];
        scores[blockIdx.x*PITCH+t]=BACK?s:s*.125f;
    }
}
template<bool BACK>
__global__ void cls_values(const real *qkv,const real *dy,real *out,real *grad,
                           const real *p,const real *ds,int heads) {
    int d=heads*64, offset=blockIdx.x%heads*64+threadIdx.x, f=blockIdx.x/heads;
    size_t base=(size_t)f*SEQ*3*d+offset;
    float x=BACK?(float)qkv[base]:0, g=BACK?(float)dy[f*d+offset]:0, sum=0;
    #pragma unroll 8
    for (int t=0;t<SEQ;t++) {
        size_t at=base+(size_t)t*3*d;
        int j=blockIdx.x*PITCH+t;
        if (BACK) {
            float s=(float)ds[j];
            sum+=s*(float)qkv[at+d];
            if (t) grad[at]=0;
            grad[at+d]=.125f*s*x;
            grad[at+2*d]=(float)p[j]*g;
        } else sum+=(float)p[j]*(float)qkv[at+2*d];
    }
    if (BACK) grad[base]=sum*.125f; else out[f*d+offset]=sum;
}
// Fewer warps per block for the register-heavy dK/dV pass.
template<int MODE> constexpr int warps=MODE==2?6:9;
template<int MODE> constexpr int tiles=(PAD/16+warps<MODE>-1)/warps<MODE>;
__device__ __forceinline__ void copy_vec(real *dst,const real *src,bool valid) {
    unsigned sm=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(sm),"l"(src),"r"(valid?16:0):"memory");
}
static constexpr int SHMEM=2*PAD*LD*sizeof(real)+3*PAD*sizeof(float);

__device__ __forceinline__ unsigned fetch_pair(const real *x,int r,int stride,int c) {
    return r<SEQ?*(const unsigned *)(x+r*stride+c):0u;
}
__device__ __forceinline__ uint4 reg_tile(const real *x,int row,int stride,int c) {
    return make_uint4(fetch_pair(x,row,stride,c),fetch_pair(x,row+8,stride,c),
                      fetch_pair(x,row,stride,c+8),fetch_pair(x,row+8,stride,c+8));
}
__device__ __forceinline__ float quad_sum(float x) {
    x+=__shfl_xor_sync(0xffffffff,x,1);
    return x+__shfl_xor_sync(0xffffffff,x,2);
}
__device__ __forceinline__ void save_rows(real *x,int stride,int row,int col,float *acc,float scale) {
    if (row<SEQ) {
        #pragma unroll
        for (int j=0;j<8;j++)
            *(unsigned *)(x+row*stride+col+8*j)=pair16(acc[4*j]*scale,acc[4*j+1]*scale);
    }
}
template<int MODE>
__global__ void __launch_bounds__(warps<MODE>*32,2) flash(const real *__restrict__ qkv, real *out, real *dqkv, const real *dy,
                      float *stats, int heads) {
    extern __shared__ __align__(16) unsigned char storage[];
    real *keys=(real *)storage, *values=keys+PAD*LD;
    float *shared_stats=(float *)(values+PAD*LD);
    int d=heads*64, frame=blockIdx.x/heads, h=blockIdx.x%heads;
    size_t qbase=(size_t)frame*SEQ*3*d+h*64, obase=(size_t)frame*SEQ*d+h*64;
    const real *q=qkv+qbase, *k=q+d, *v=k+d;
    float *rows=stats+blockIdx.x*SEQ*3;
    constexpr int WARPS=warps<MODE>;
    int lane=threadIdx.x%32, warp=threadIdx.x/32+blockIdx.y*WARPS;
    int r=warp*16+lane/4, c=(lane%4)*2;
    // Shared K,V for the row pass. Shared Q,dO for the column pass.
    for (int i=threadIdx.x;i<PAD*8;i+=WARPS*32) {
        int row=i/8, col=(i%8)*8;
        const real *src0=MODE==2?q:k, *src1=MODE==2?dy+obase:v;
        int offset=row<SEQ?row*d:0;
        copy_vec(keys+row*LD+col,src0+offset*3+col,row<SEQ);
        copy_vec(values+row*LD+col,src1+offset*(MODE==2?1:3)+col,row<SEQ);
    }
    asm volatile("cp.async.commit_group;":::"memory");
    if (MODE==2) for (int i=threadIdx.x;i<PAD;i+=WARPS*32)
        for (int j=0;j<3;j++) shared_stats[j*PAD+i]=i<SEQ?rows[j*SEQ+i]:0.f;

    uint4 a[4], b[4];
    float acc[32]={}, dv[32]={}, mx[2]={-INFINITY,-INFINITY}, den[2]={}, dot[2]={};
    #pragma unroll
    for (int j=0;j<4;j++) {
        a[j]=reg_tile(MODE==2?k:q,r,3*d,c+j*16);
        if (MODE) b[j]=reg_tile(MODE==2?v:dy+obase,r,MODE==2?3*d:d,c+j*16);
    }
    if (MODE==1) {
        #pragma unroll
        for (int i=0;i<2;i++) {
            int row=r+8*i;
            if (row<SEQ) {
                mx[i]=rows[row]; den[i]=rows[row+SEQ];
                #pragma unroll
                for (int j=0;j<8;j++) {
                    int off=row*d+c+j*8;
                    dot[i]+=(float)out[obase+off]*(float)dy[obase+off]
                           +(float)out[obase+off+1]*(float)dy[obase+off+1];
                }
            }
            dot[i]=quad_sum(dot[i]);
            if (row<SEQ && c==0) rows[row+2*SEQ]=dot[i];
        }
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    if (warp>=PAD/16) return;
    #pragma unroll 1
    for (int start=0;start<PAD;start+=16) {
        int base=(start+lane%16)*LD+(lane/16)*8;
        float s[8]={}, dp[8]={}, prob[8];
        #pragma unroll
        for (int j=0;j<4;j++) {
            uint4 x=load_tile<false>(keys+base+j*16);
            mma16(a[j],x.x,x.z,s); mma16(a[j],x.y,x.w,s+4);
            if (MODE) {
                uint4 y=load_tile<false>(values+base+j*16);
                mma16(b[j],y.x,y.z,dp); mma16(b[j],y.y,y.w,dp+4);
            }
        }
        #pragma unroll
        for (int i=0;i<2;i++) {
            float peak=-INFINITY;
            #pragma unroll
            for (int j=0;j<4;j++) {
                int col=start+c+(j/2)*8+j%2, u=i*2+(j/2)*4+j%2;
                s[u]=col<SEQ?s[u]*.125f:-INFINITY;
                peak=fmaxf(peak,s[u]);
            }
            if (!MODE) {
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
                peak=fmaxf(mx[i],peak);
                float factor=__expf(mx[i]-peak);
                den[i]*=factor; mx[i]=peak;
                #pragma unroll
                for (int j=0;j<8;j++) {
                    acc[4*j+2*i]*=factor; acc[4*j+2*i+1]*=factor;
                }
            }
            float sum=0;
            #pragma unroll
            for (int j=0;j<4;j++) {
                int col=start+c+(j/2)*8+j%2, u=i*2+(j/2)*4+j%2;
                float hi=MODE==2?shared_stats[col]:mx[i];
                float z=__expf(s[u]-hi);
                if (MODE) {
                    z*=MODE==2?shared_stats[PAD+col]:den[i];
                    prob[u]=z;
                    s[u]=z*(dp[u]-(MODE==2?shared_stats[2*PAD+col]:dot[i]))*.125f;
                } else { sum+=z; s[u]=z; }
            }
            if (!MODE) den[i]+=quad_sum(sum);
        }
        uint4 p=make_uint4(pair16(s[0],s[1]),pair16(s[2],s[3]),
                           pair16(s[4],s[5]),pair16(s[6],s[7]));
        #pragma unroll
        for (int j=0;j<4;j++) {
            uint4 y=load_tile<true>((MODE?keys:values)+base+j*16);
            mma16(p,y.x,y.y,acc+8*j); mma16(p,y.z,y.w,acc+8*j+4);
            if (MODE==2) {
                uint4 t=make_uint4(pair16(prob[0],prob[1]),pair16(prob[2],prob[3]),
                                   pair16(prob[4],prob[5]),pair16(prob[6],prob[7]));
                y=load_tile<true>(values+base+j*16);
                mma16(t,y.x,y.y,dv+8*j); mma16(t,y.z,y.w,dv+8*j+4);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<2;i++) {
        int row=r+8*i;
        if (!MODE) {
            save_rows(out+obase,d,row,c,acc+2*i,1.f/den[i]);
            if (row<SEQ && c==0) { rows[row]=mx[i]; rows[row+SEQ]=1.f/den[i]; }
        } else {
            save_rows(dqkv+qbase+(MODE==2?d:0),3*d,row,c,acc+2*i,1.f);
            if (MODE==2) save_rows(dqkv+qbase+2*d,3*d,row,c,dv+2*i,1.f);
        }
    }
}
#endif

static void attend(Model *m, Node *o, int back, float rate, unsigned salt) {
    int n=o->aux, d=o->dim, h=o->heads, k=d/h, b=o->a->rows/n, q=o->rows/b;
    real *in=o->a->x, *g=o->a->g;
    if (o->drop) {
        #define TEMP(B) temporal<B><<<(b*h+7)/8,256,0,stream>>>( \
            in,o->x,g,o->g,b,h,k,rate,m->rng,salt)
        if (back) TEMP(true); else TEMP(false);
        #undef TEMP
        return;
    }
#ifdef FP16
    if (fast_attn && n==SEQ && q==1 && k==64) {
        real *p=o->cache, *ds=m->work;
        if (!back) {
            cls_scores<false><<<b*h,256,0,stream>>>(in,NULL,p,h);
            softmax<false>(p,ds,b*h,n);
            cls_values<false><<<b*h,64,0,stream>>>(in,NULL,o->x,NULL,p,NULL,h);
        } else {
            cls_scores<true><<<b*h,256,0,stream>>>(in,o->g,ds,h);
            softmax<true>(p,ds,b*h,n);
            cls_values<true><<<b*h,64,0,stream>>>(in,o->g,NULL,g,p,ds,h);
        }
        return;
    }
    if (fast_attn && n==SEQ && q==n && k==64) {
        #define FLASH(MODE) flash<MODE><<<dim3(b*h,tiles<MODE>),warps<MODE>*32,SHMEM,stream>>>( \
            in,o->x,g,o->g,(float *)o->cache,h)
        if (!back) FLASH(0);
        else { FLASH(1); FLASH(2); }
        #undef FLASH
        return;
    }
#endif
    float scale=1.f/sqrtf((float)k);
    int pitch=(n+7)&~7;
    size_t si=(size_t)n*3*d, so=(size_t)q*d, sp=(size_t)q*pitch;
    if (back && q<n) GPU(cudaMemsetAsync(g,0,count(o->a)*sizeof(real),stream));
    // Keep QKV interleaved. Stride over frames independently for each head.
    for (int j=0;j<h;j++) {
        real *Q=in+j*k, *K=Q+d, *V=K+d, *P=o->cache+j*b*sp, *ds=m->work+j*b*sp;
        if (!back) mm<0,1>(q,n,k,scale,Q,3*d,K,3*d,0,P,pitch,b,si,si,sp);
        else {
            mm<1,0>(n,k,q,1,P,pitch,o->g+j*k,d,0,g+j*k+2*d,3*d,b,sp,so,si);
            mm<0,1>(q,n,k,1,o->g+j*k,d,V,3*d,0,ds,pitch,b,so,si,sp);
        }
    }
    if (back) softmax<true>(o->cache,m->work,b*h*q,n);
    else softmax<false>(o->cache,m->work,b*h*q,n);
    for (int j=0;j<h;j++) {
        real *Q=in+j*k, *K=Q+d, *V=K+d, *P=o->cache+j*b*sp, *ds=m->work+j*b*sp;
        if (!back) mm<0,0>(q,k,n,1,P,pitch,V,3*d,0,o->x+j*k,d,b,sp,si,so);
        else {
            mm<0,0>(q,k,n,scale,ds,pitch,K,3*d,0,g+j*k,3*d,b,sp,si,si);
            mm<1,0>(n,k,q,scale,ds,pitch,Q,3*d,0,g+j*k+d,3*d,b,sp,si,si);
        }
    }
}

__global__ void random_directions(float *dirs, int d, const unsigned *rng) {
    int i=blockIdx.x*d;
    float ss=0;
    for (int j=threadIdx.x;j<d;j+=blockDim.x) {
        float a=gaussian(*rng,i+j); dirs[i+j]=a; ss+=a*a;
    }
    float inv=rsqrtf(reduce(ss));
    for (int j=threadIdx.x;j<d;j+=blockDim.x) dirs[i+j]*=inv;
}

// Each CTA sees precisely one frame position and one projection. The common
// case uses one sincos per sample and no temporary quadrature tensor.
template<int ITEMS>
__global__ void sigreg(const float *proj, float *grad, float *metrics, int batch, int dirs) {
    int t=blockIdx.x%F, u=blockIdx.x/F, lane=threadIdx.x;
    float co[ITEMS], si[ITEMS], cs[ITEMS], sn[ITEMS], g[ITEMS]={};
    #pragma unroll
    for (int j=0;j<ITEMS;j++) {
        int i=j*blockDim.x+lane;
        float ang=i<batch?proj[(u*batch+i)*F+t]*.1875f:0.f;
        sincosf(ang,si+j,co+j);
        cs[j]=i<batch?1.f:0.f; sn[j]=0;
    }
    float acc=0;
    #pragma unroll 1
    for (int l=1;l<=16;l++) {
        float k=l*.1875f, phi=expf(-.5f*k*k), wt=(l==16?.1875f:.375f)*phi;
        float re=0, im=0;
        #pragma unroll
        for (int j=0;j<ITEMS;j++) {
            float c=cs[j];
            cs[j]=co[j]*c-si[j]*sn[j]; sn[j]=si[j]*c+co[j]*sn[j];
            re+=cs[j]; im+=sn[j];
        }
        float x=reduce(re)/batch-phi;
        float y=reduce(im)/batch;
        acc+=wt*(x*x+y*y);
        #pragma unroll
        for (int j=0;j<ITEMS;j++) g[j]+=wt*k*(y*cs[j]-x*sn[j]);
    }
    if (!lane) atomicAdd(metrics+1,acc*batch/(F*dirs));
    #pragma unroll
    for (int j=0;j<ITEMS;j++) {
        int i=j*blockDim.x+lane;
        if (i<batch) grad[(u*batch+i)*F+t]=g[j]*(2*.09f/(F*dirs));
    }
}
__global__ void mse_kernel(real *dz, real *dy, const real *z, const real *y, const float *reg_grad,
                           int d, int size, float *metrics, int training) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float delta=0;
    if (i<size) {
        int j=i+(1+i/(T*d))*d;
        delta=(float)y[i]-(float)z[j];
        if (training) {
            float grad=2*delta/size;
            dy[i]=LOSS_SCALE*grad; dz[j]=LOSS_SCALE*(reg_grad[j]-grad);
            if (i%(T*d)<d) dz[j-d]=LOSS_SCALE*reg_grad[j-d];
        }
    }
    float ss=reduce(delta*delta);
    if (!threadIdx.x) atomicAdd(metrics,ss/size);
}
static void objective(Model *m, int training) {
    int b=m->batch, p=m->s.dirs, d=m->s.d;
    float *buf=(float *)m->work;
    GPU(cudaMemsetAsync(m->metrics,0,4*sizeof(float),stream));
    random_directions<<<p,128,0,stream>>>(m->dirs,d,m->rng);
    cast_kernel<<<blocks(count(m->z)),THREADS,0,stream>>>(buf,m->z->x,count(m->z));
    mm<0,1>(p,b*F,d,1,m->dirs,d,buf,d,0,m->projected,b*F);
    #define SIG(N,L) sigreg<N><<<p*F,L,0,stream>>>(m->projected,m->dproj,m->metrics,b,p)
    if (b<=32) SIG(1,32);
    else if (b<=128) SIG(1,128);
    else if (b<=512) SIG(2,256);
    else SIG(16,256);
    #undef SIG
    if (training) mm<1,0>(b*F,d,p,1,m->dproj,b*F,m->dirs,d,0,buf,d);
    mse_kernel<<<blocks(count(m->pred)),THREADS,0,stream>>>(m->z->g,m->pred->g,m->z->x,m->pred->x,
        buf,d,count(m->pred),m->metrics,training);
}

__global__ void norm_sq(float *dw, size_t n, float *stats) {
    float val=0;
    for (size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x)
    {
        float g=dw[i]/LOSS_SCALE;
        if (LOSS_SCALE!=1.f) dw[i]=g;
        val+=g*g;
    }
    val=reduce(val);
    if (!threadIdx.x) atomicAdd(stats+2,val);
}
__global__ void clip(float *stats) {
    stats[2]=sqrtf(stats[2]); stats[3]=fminf(1,1.f/(stats[2]+1e-6f));
}
__global__ void adamw(float *w, real *wp, const float *dw, float *m, float *v, size_t n,
                      const float *stats, float lr, float cm, float cv, size_t pad_at) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        float g=dw[i]*stats[3];
        float a=m[i]=.9f*m[i]+.1f*g;
        float s=v[i]=.999f*v[i]+.001f*g*g;
        float next=w[i]*(1-lr*.001f)-lr*(a*cm)/(sqrtf(s*cv)+1e-8f);
        w[i]=next;
#ifdef FP16
        wp[i+(i>=pad_at?(-pad_at)&7:0)]=next;
#endif
    }
}
static void update(Model *m, int step, float lr) {
    float cm=1.f/(1.f-(float)pow(.9,step+1)), cv=1.f/(1.f-(float)pow(.999,step+1));
    norm_sq<<<1024,THREADS,0,stream>>>(m->dw,m->weights,m->metrics);
    clip<<<1,1,0,stream>>>(m->metrics);
    adamw<<<blocks(m->weights),THREADS,0,stream>>>(m->w,m->wp,m->dw,m->m,m->v,m->weights,
                                                  m->metrics,lr,cm,cv,m->pad_at);
    GPU(cudaGetLastError());
}

// Host driver shared by both executables. No runtime framework or Python.
#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *map, *pixels;
    const uint32_t *train, *val;
    const float *actions;
    size_t bytes;
    uint32_t size, rows, nt, nv;
} Data;

static Data dataset(const char *path) {
    Data d;
    struct stat st;
    int fd=open(path,O_RDONLY);
    require(fd>=0 && fstat(fd,&st)==0 && st.st_size>=80,"cannot open packed data");
    d.bytes=(size_t)st.st_size;
    d.map=(const uint8_t *)mmap(NULL,d.bytes,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    require(d.map!=MAP_FAILED && !memcmp(d.map,"PUSHT01",8),"expected pack.py data");
    const uint32_t *h=(const uint32_t *)(d.map+8);
    d.size=h[0]; d.rows=h[1]; d.nt=h[2]; d.nv=h[3];
    require(d.size && d.size<=1024 && d.nt && d.nv && d.rows>=F*SKIP &&
            d.bytes==80+4*((size_t)d.nt+d.nv)+(size_t)d.rows*(8+3*d.size*d.size),
            "invalid packed data size");
    d.train=(const uint32_t *)(d.map+80);
    d.val=d.train+d.nt; d.actions=(const float *)(d.val+d.nv);
    d.pixels=(const uint8_t *)(d.actions+2*(size_t)d.rows);
    return d;
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static void init_model(Model *m, int src, unsigned seed) {
    size_t bytes=m->weights*sizeof(float);
    float *w=(float *)malloc(bytes), *bn=(float *)calloc(m->buffers,sizeof(float));
    require(w && bn,"out of host memory");
    size_t pos=0;
    for (int i=0;i<m->np;i++) {
        Part part=m->parts[i];
        for (size_t j=0;j<part.n;j++,pos++) {
            uint32_t idx=(uint32_t)pos;
            switch (part.init) {
            case NORMAL: w[pos]=gaussian(seed,idx)*part.scale; break;
            case UNIFORM: w[pos]=(2*uniform01(seed+idx)-1)*part.scale; break;
            case ONE: w[pos]=1; break;
            case ZERO: w[pos]=0; break;
            }
        }
    }
    for (size_t i=0;i<m->buffers;i++) bn[i]=(float)((i/m->s.proj)%2);
    m->w=(float *)allocate(bytes);
    m->m=(float *)allocate(bytes);
    m->v=(float *)allocate(bytes);
    m->dw=(float *)allocate(bytes);
    m->bn=(float *)allocate(m->buffers*sizeof(float));
    upload(m->w,w,bytes);
    upload(m->bn,bn,m->buffers*sizeof(float));
    free(w); free(bn);
    m->arena=(real *)allocate(sizeof(real)*m->activations);
    m->grads=(real *)allocate(sizeof(real)*m->gradients);
    m->work=(real *)allocate(sizeof(real)*m->scratch);
    m->aux=(float *)allocate(sizeof(float)*m->stats);
    m->metrics=(float *)allocate(4*sizeof(float));
    m->dirs=(float *)allocate(sizeof(float)*(size_t)m->s.dirs*m->s.d);
    size_t projects=sizeof(float)*(size_t)m->batch*F*m->s.dirs;
    m->projected=(float *)allocate(projects);
    m->dproj=(float *)allocate(projects);
    m->src=src;
    m->rgb=(uint8_t *)allocate((size_t)m->batch*F*src*src*3);
    m->act=(float *)allocate((size_t)m->batch*T*A*sizeof(float));
    m->rng=(unsigned *)allocate(sizeof(unsigned));
    for (int i=0;i<m->n;i++) {
        Node *o=m->nodes+i;
        o->x=m->arena+o->off;
        o->g=o->kind==INPUT ? NULL : m->grads+o->grad;
        if (o->kind==ATTN) o->cache=m->arena+o->extra;
        if (o->kind==LN || o->kind==BN) o->stats=m->aux+o->extra;
    }
    setup(m);
}
static void cleanup(Model *m) {
    finish(m);
    void *all[]={m->w,m->m,m->v,m->dw,m->bn,m->arena,m->grads,m->work,m->aux,
                 m->metrics,m->dirs,m->projected,m->dproj,m->rgb,m->act,m->rng};
    for (size_t i=0;i<sizeof(all)/sizeof(*all);i++) release(all[i]);
}

static void pass(Model *m, int back, int training) {
    for (int j=0;j<m->n;j++) {
        Node *o=m->nodes+(back?m->n-1-j:j);
        float rate=training && o->drop ? m->dropout : 0;
        unsigned salt=mix((uint32_t)(o-m->nodes)+1);
        switch (o->kind) {
        case INPUT: break;
        case LINEAR: dense(m,o,back,rate,salt); break;
        case LN: case BN: normalization(m,o,back,training); break;
        case ATTN: attend(m,o,back,rate,salt); break;
        case GELU:
            if (rate && back) bias_kernel<true><<<blocks(count(o)),THREADS,0,stream>>>(
                o->g,NULL,count(o),o->dim,rate,m->rng,salt);
            element(m,o,back);
            if (rate && !back) bias_kernel<true><<<blocks(count(o)),THREADS,0,stream>>>(
                o->x,NULL,count(o),o->dim,rate,m->rng,salt);
            break;
        default: element(m,o,back);
        }
        mark(o->kind==LINEAR?(back?16:14):(int)o->kind);
    }
}
static void compute(Model *m, int training) {
    prepare(m); mark(0);
    pass(m,0,training);
    objective(m,training); mark(13);
    if (training) pass(m,1,1);
}

static void file_io(FILE *f, void *p, size_t n, int save) {
    require((save?fwrite(p,1,n,f):fread(p,1,n,f))==n,"short file read/write");
}
static void array_io(FILE *f, float *x, size_t n, int save) {
    size_t cap=n<(1<<20)?n:(1<<20);
    float *host=(float *)malloc(cap*sizeof(float));
    require(host!=NULL,"out of host memory");
    for (size_t i=0;i<n;i+=cap) {
        size_t bytes=sizeof(float)*(n-i<cap?n-i:cap);
        if (save) download(host,x+i,bytes);
        file_io(f,host,bytes,save);
        if (!save) upload(x+i,host,bytes);
    }
    free(host);
}
typedef struct {
    char magic[8];
    Shape s;
    int batch, steps;
    uint32_t seed;
    float lr, dropout;
    uint8_t identity[32];
} Run;
static int checkpoint(Model *m, const char *path, Run run, int step, int save, int raw) {
    char tmp[4096];
    int len=snprintf(tmp,sizeof(tmp),"%s.tmp.%ld",path,(long)getpid());
    require(len>0 && len<(int)sizeof(tmp),"path too long");
    FILE *f=fopen(save?tmp:path,save?"wbx":"rb");
    require(f!=NULL,"cannot open weights/checkpoint");
    if (!raw) {
        Run actual=run;
        file_io(f,&actual,sizeof(actual),save);
        require(!memcmp(&actual,&run,sizeof(run)),"checkpoint configuration or data differs");
        file_io(f,&step,sizeof(step),save);
        require(step>=0 && step<=run.steps,"invalid step");
    }
    array_io(f,m->w,m->weights,save);
    array_io(f,m->bn,m->buffers,save);
    if (!raw) { array_io(f,m->m,m->weights,save); array_io(f,m->v,m->weights,save); }
    require(save || fgetc(f)==EOF,"unexpected trailing bytes");
    require(!fclose(f),"file close failed");
    if (save) require(!rename(tmp,path),"checkpoint rename failed");
    return step;
}
static void dump_tensor(FILE *f, Node *o) {
    size_t n=count(o);
    real *a=(real *)malloc(n*sizeof(real));
    float *b=(float *)malloc(n*sizeof(float));
    require(a && b,"trace allocation failed");
    download(a,o->x,n*sizeof(real));
    for (size_t i=0;i<n;i++) b[i]=(float)a[i];
    file_io(f,b,n*sizeof(float),1); free(a); free(b);
}
static void trace(Model *m, const char *path, int training) {
    FILE *f=fopen(path,"wbx");
    require(f!=NULL,"cannot create parity trace");
    dump_tensor(f,m->pixels); dump_tensor(f,m->actions);
    array_io(f,m->dirs,(size_t)m->s.d*m->s.dirs,1);
    dump_tensor(f,m->z); dump_tensor(f,m->pred);
    array_io(f,m->metrics,3,1);
    if (training) {
        // Seeds let the PyTorch oracle replay the same four masks per predictor block.
        unsigned rng;
        download(&rng,m->rng,sizeof(rng));
        for (int i=0;i<m->n;i++) if (m->nodes[i].drop) {
            uint32_t salt=rng^mix((uint32_t)i+1);
            file_io(f,&salt,sizeof(salt),1);
        }
        array_io(f,m->dw,m->weights,1);
    }
    require(!fclose(f),"trace close failed");
}
static int number(const char *s, int lo, int hi) {
    char *end=NULL;
    long v=strtol(s,&end,10);
    require(s!=end && !*end && v>=lo && v<=hi,"invalid integer option");
    return (int)v;
}
static float decimal_option(const char *s, float lo, float hi) {
    char *end=NULL;
    float v=strtof(s,&end);
    require(s!=end && !*end && v>=lo && v<=hi,"invalid decimal option");
    return v;
}
static void help(void) {
    puts("train --data push.bin [--model lewm|clean|tiny] [--batch B] [--steps N]\n"
         "      [--seed S] [--lr LR] [--dropout P] [--warmup N] [--log N] [--val N]\n"
         "      [--stop STEP] [--save FILE] [--resume FILE | --load FLOATS] [--export FLOATS]\n"
         "      [--eval] [--trace FILE] [--plan] [--side N --patch N --width N --heads N --depth N]\n"
         "Defaults: lewm, batch 4, steps 10, lr 5e-5, dropout 0.1, seed 3072.\n"
         "--warmup excludes initial updates from timing. --stop preserves the full LR schedule.");
#ifdef LEWM_SPLIT_K_EXPERIMENT
    puts("      [--split-k auto|1..64] (eligible " LEWM_SPLIT_K_EXPERIMENT " weight gradients)");
#endif
}
int main(int argc, char **argv) {
    int batch=4, steps=10, stop=0, warmup=0, log_interval=10, val=1, eval=0, plan=0;
    int side=0, patch=0, width=0, depth=0, heads=0;
    unsigned seed=3072;
    float lr=5e-5f, dropout=.1f;
    const char *path=NULL, *save=NULL, *resume=NULL, *load=NULL, *dump=NULL, *out=NULL;
    Shape s=clean; s.published=1;
    for (int i=1;i<argc;i++) {
        const char *flag=argv[i];
        if (!strcmp(flag,"--help")) { help(); return 0; }
        if (!strcmp(flag,"--eval")) { eval=1; continue; }
        if (!strcmp(flag,"--plan")) { plan=1; continue; }
        require(++i<argc,"missing option value");
        const char *v=argv[i];
        if (!strcmp(flag,"--data")) path=v;
        else if (!strcmp(flag,"--save")) save=v;
        else if (!strcmp(flag,"--resume")) resume=v;
        else if (!strcmp(flag,"--load")) load=v;
        else if (!strcmp(flag,"--trace")) dump=v;
        else if (!strcmp(flag,"--export")) out=v;
        else if (!strcmp(flag,"--model")) {
            if (!strcmp(v,"tiny")) s=tiny;
            else { require(!strcmp(v,"lewm") || !strcmp(v,"clean"),"unknown model");
                   s=clean; s.published=!strcmp(v,"lewm"); }
        }
        else if (!strcmp(flag,"--batch")) batch=number(v,1,4096);
#ifdef LEWM_SPLIT_K_EXPERIMENT
        else if (!strcmp(flag,"--split-k")) {
            split_k.report=true;
            split_k.requested=!strcmp(v,"auto")?0:number(v,1,64);
        }
#endif
        else if (!strcmp(flag,"--steps")) steps=number(v,1,1000000000);
        else if (!strcmp(flag,"--stop")) stop=number(v,1,1000000000);
        else if (!strcmp(flag,"--warmup")) warmup=number(v,0,1000000000);
        else if (!strcmp(flag,"--log")) log_interval=number(v,1,1000000000);
        else if (!strcmp(flag,"--val")) val=number(v,0,1000000);
        else if (!strcmp(flag,"--seed")) seed=(unsigned)number(v,0,INT_MAX);
        else if (!strcmp(flag,"--lr")) lr=decimal_option(v,0,1);
        else if (!strcmp(flag,"--dropout")) dropout=decimal_option(v,0,.99f);
        else if (!strcmp(flag,"--side")) side=number(v,1,1024);
        else if (!strcmp(flag,"--patch")) patch=number(v,1,256);
        else if (!strcmp(flag,"--width")) width=number(v,1,16384);
        else if (!strcmp(flag,"--depth")) depth=number(v,1,256);
        else if (!strcmp(flag,"--heads")) heads=number(v,1,256);
        else { help(); return 1; }
    }
    if (side) s.side=side;
    if (patch) s.patch=patch;
    if (width) s.d=width;
    if (depth) s.depth=depth;
    if (heads) s.heads=heads;
    require(!(s.side%s.patch) && !(s.d%s.heads) && s.side/s.patch<=32,"invalid grid or heads");
    int n=1+(s.side/s.patch)*(s.side/s.patch);
    require(plan || ((size_t)batch*F*n*4*s.d<=INT_MAX && (size_t)batch*F*3*s.side*s.side<=INT_MAX),
            "single-device activation exceeds indexing limit");
    require(!resume || !load,"choose either --resume or --load");
    if (!stop) stop=steps;
    require(stop<=steps && (eval?val>0:warmup<stop),"invalid stop, validation or timing warmup");
    setvbuf(stdout,NULL,_IOLBF,0);
    Model *m=(Model *)calloc(1,sizeof(Model));
    require(m!=NULL,"model allocation failed");
#ifdef FP16
    fast_attn=getenv("LEWM_NO_FLASH")==NULL && n==257 && s.d/s.heads==64;
    if (fast_attn && !plan) {
        int dev, limit;
        GPU(cudaGetDevice(&dev));
        GPU(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev));
        fast_attn=limit>=SHMEM;
        if (fast_attn) {
            GPU(cudaFuncSetAttribute(flash<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHMEM));
            GPU(cudaFuncSetAttribute(flash<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHMEM));
            GPU(cudaFuncSetAttribute(flash<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,SHMEM));
        }
    }
    printf("fused_attention=%d\n",(int)fast_attn);
#endif
#ifdef HOPPER
    if (!plan) setup_hopper();
#endif
    build(m,s,batch);
    m->dropout=dropout;
    printf("backend=%s bytes_per_activation=%zu parameters=%zu batch=%d side=%d patch=%d "
           "tokens=%d depth=%d width=%d seed=%u weights_grad_adam_GB=%.4f activation_GB=%.4f\n",
           backend,sizeof(real),m->weights,batch,s.side,s.patch,n,s.depth,s.d,seed,
           16e-9*m->weights,1e-9*sizeof(real)*(m->activations+m->gradients+m->scratch));
#ifdef LEWM_SPLIT_K_EXPERIMENT
    if (split_k.report) {
        printf("split_k_kernel=%s split_k_request=",LEWM_SPLIT_K_EXPERIMENT);
        if (split_k.requested) printf("%d\n",split_k.requested);
        else puts("auto");
    }
#endif
    if (plan) { free(m); return 0; }
    size_t free_mem, total_mem;
    GPU(cudaMemGetInfo(&free_mem,&total_mem));
    size_t minimum=16*m->weights+sizeof(real)*(m->activations+m->gradients+m->scratch);
    if (sizeof(real)==2) minimum+=sizeof(real)*(m->weights+7);
    require(minimum<=free_mem,"model exceeds free device memory, see --plan");
    require(path!=NULL,"--data is required");
    require((!dump || strcmp(dump,path)) && (!out || strcmp(out,path)) && (!save || strcmp(save,path)),
            "an output path matches the input data");
    Data data=dataset(path);
    Run run={"LEWM001",s,batch,steps,seed,lr,dropout,{0}};
    memcpy(run.identity,data.map+40,32);
    printf("source=%u train_windows=%u val_windows=%u id=",data.size,data.nt,data.nv);
    for (int j=0;j<32;j++) printf("%02x",run.identity[j]);
    puts("");
    init_model(m,data.size,seed);
    size_t available, capacity;
    GPU(cudaMemGetInfo(&available,&capacity));
    size_t pixel_bytes=(size_t)data.rows*3*data.size*data.size;
    if (!getenv("LEWM_STREAM") && available>pixel_bytes+(1ULL<<30)) {
        GPU(cudaMalloc(&m->resident,pixel_bytes));
        upload(m->resident,data.pixels,pixel_bytes);
        m->starts=(unsigned *)allocate(sizeof(unsigned)*batch);
    }
    printf("input=%s rgb_bytes=%zu\n",m->resident?"resident":"stream",pixel_bytes);
    int first=0;
    if (resume || load) first=checkpoint(m,resume?resume:load,run,0,0,load!=NULL);
    require(eval || first+warmup<stop,"no timed steps");
    size_t frame=3*(size_t)data.size*data.size, rgb_bytes=batch*F*frame;
    size_t action_bytes=(size_t)batch*T*A*sizeof(float);
    uint8_t *rgb=(uint8_t *)malloc(m->resident?1:rgb_bytes);
    unsigned starts[4096];
    float *actions=(float *)malloc(action_bytes);
    require(rgb && actions,"batch allocation failed");
    int nw=steps/20>0?steps/20:1;
    double start=0, validation=0;
    int train_end=eval?first:stop;
    for (int i=first;i<train_end+val;i++) {
        int train=i<train_end, step=train?i:i-train_end;
        if (train && i==first+warmup) { sync_device(); start=seconds(); }
        uint32_t key=mix(seed^mix((uint32_t)step)^(train?0x91ce7u:0xbeefu));
        unsigned rng=mix(key^0x7160ab1u);
        for (int j=0;j<batch;j++) {
            uint32_t ix=mix(key+j), row=train?data.train[ix%data.nt]:data.val[ix%data.nv];
            require(row<=data.rows-F*SKIP,"window outside dataset");
            starts[j]=row;
            if (!m->resident) for (int t=0;t<F;t++)
                memcpy(rgb+(j*F+t)*frame,data.pixels+(row+t*SKIP)*frame,frame);
            memcpy(actions+(size_t)j*T*A,data.actions+2*(size_t)row,T*A*sizeof(float));
        }
        if (m->resident) upload(m->starts,starts,batch*sizeof(unsigned));
        else upload(m->rgb,rgb,rgb_bytes);
        upload(m->act,actions,action_bytes);
        upload(m->rng,&rng,sizeof(rng));
        run_device(m,train,compute);

        if (train) {
            float mult=step<nw?(float)(step+1)/nw:
                .5f*(1.f+cosf(3.14159265359f*(step-nw)/(steps-nw)));
            update(m,step,lr*mult);
        }
        int last=train && i+1==train_end;
        if (!train || last || (i+1)%log_interval==0 || i==first) {
            float stats[3];
            download(stats,m->metrics,sizeof(stats));
            require(isfinite(stats[0]+stats[1]+stats[2]),"nonfinite loss or gradient");
            if (train) printf("step=%d mse=%.9g sigreg=%.9g loss=%.9g grad_norm=%.9g\n",
                              i+1,stats[0],stats[1],stats[0]+.09*stats[1],stats[2]);
            else validation+=stats[0];
        }
        if (last) {
            sync_device();
            double elapsed=seconds()-start;
            int timed=train_end-first-warmup;
            printf("timed_steps=%d seconds=%.6f ms/step=%.4f windows/s=%.2f frames/s=%.2f\n",
                   timed,elapsed,elapsed*1000/timed,(double)timed*batch/elapsed,(double)timed*batch*F/elapsed);
        }
        if (dump && (last || (eval && !step))) trace(m,dump,train);
    }
    if (val) printf("validation_batches=%d val_mse=%.9g\n",val,validation/val);
#ifdef LEWM_SPLIT_K_EXPERIMENT
    if (split_k.report)
        printf("split_k_dispatches=%llu split_k_min=%d split_k_max=%d\n",
               split_k.dispatches,split_k.smallest,split_k.largest);
#endif
    if (save) checkpoint(m,save,run,train_end,1,0);
    if (out) checkpoint(m,out,run,train_end,1,1);
    free(rgb); free(actions); munmap((void *)data.map,data.bytes); cleanup(m); free(m);
    return 0;
}
