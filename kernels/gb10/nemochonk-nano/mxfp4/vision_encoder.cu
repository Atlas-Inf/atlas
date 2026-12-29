// SPDX-License-Identifier: AGPL-3.0-only
// Qwen's residual, tanh GELU, row softmax and head scatter. Pixtral uses
// adjacent complex pairs with alternating Y/X frequencies instead of half RoPE.
#include "../../qwen3.8-flash-next/nvfp4/vision_encoder.cu"
using Pix = __nv_bfloat16;

extern "C" __global__ void pixtral_split(const Pix *q, const Pix *k, const Pix *v,
    Pix *qr, Pix *kr, Pix *vt, unsigned rows, unsigned width) {
    unsigned t=blockIdx.x, head=blockIdx.y, d=threadIdx.x, j=d%32;
    float coord=d<32 ? t/width : t%width;
    float phase=coord*powf(10000.f,-float(2*j+(d>=32))/64.f);
    float c=cosf(phase), s=sinf(phase);
    unsigned src=(t*16+head)*128+2*d, dst=(head*rows+t)*128+2*d;
    for(int i=0;i<2;i++) {
        const Pix *in=i?k:q;
        Pix *out=i?kr:qr;
        float a=float(in[src]), b=float(in[src+1]);
        out[dst]=Pix(a*c-b*s);
        out[dst+1]=Pix(a*s+b*c);
        vt[(head*128+2*d+i)*rows+t]=v[src+i];
    }
}

extern "C" __global__ void pixtral_gate(const Pix *gate, Pix *up) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    float x=float(gate[i]);
    up[i]=Pix((x/(1.f+expf(-x)))*float(up[i]));
}

// Unfold 2 x 2 windows with channels outermost, then dy, dx.
extern "C" __global__ void pixtral_merge(const Pix *x, Pix *out, unsigned width) {
    unsigned t=blockIdx.x, col=t%(width/2), row=t/(width/2);
    for(unsigned i=threadIdx.x;i<8192;i+=256) {
        unsigned patch=(row*2+(i%4)/2)*width+col*2+i%2;
        out[t*8192+i]=x[patch*2048+i/4];
    }
}

// Keep the token embedding table immutable. Populate all three residual lanes
// only for positions in the current image map, leaving row separators untouched.
extern "C" __global__ void pixtral_insert(const Pix *features, const int *map,
    Pix *res, unsigned start) {
    int t=blockIdx.x, index=map[start+t];
    if(index<0) return;
    for(int i=threadIdx.x;i<3072;i+=256) {
        Pix value=features[index*3072+i];
        for(int a=0;a<3;a++) res[(3*t+a)*3072+i]=value;
    }
}
