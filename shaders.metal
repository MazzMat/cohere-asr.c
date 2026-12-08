/* This file is appended to gpu_kernels.h at build time. */
#include <metal_simdgroup_matrix>

/* Pad only the time axis. All input and output channel counts in these
 * checkpoints are multiples of 32. */
kernel void pack_rows(device half *dst [[buffer(0)]],
                      device const float *src [[buffer(1)]],
                      constant Params &s [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if(i<uint(s.p)) dst[i]=i<uint(s.n)?half(src[i]):half(0);
}

/* 32x32 output per threadgroup. Each SIMD group owns a 16x16 sub-tile.
 * W is already in [out,in] order, so transpose while loading its fragments. */
kernel void matmul(device float *out [[buffer(0)]],
                   device const half *x [[buffer(1)]],
                   device const half *w [[buffer(2)]],
                   constant Params &s [[buffer(4)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint laneid [[thread_index_in_simdgroup]]) {
    uint m=s.n,n=s.p,k=s.q;
    uint row=group.y*32+(sg/2)*16,col=group.x*32+(sg%2)*16;
    simdgroup_float8x8 acc00=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 acc01=acc00,acc10=acc00,acc11=acc00;
    for(uint i=0;i<k;i+=8) {
        simdgroup_half8x8 a0,a1,b0,b1;
        simdgroup_load(a0,x+row*k+i,k);
        simdgroup_load(a1,x+(row+8)*k+i,k);
        simdgroup_load(b0,w+col*k+i,k,ulong2(0),true);
        simdgroup_load(b1,w+(col+8)*k+i,k,ulong2(0),true);
        simdgroup_multiply_accumulate(acc00,a0,b0,acc00);
        simdgroup_multiply_accumulate(acc01,a0,b1,acc01);
        simdgroup_multiply_accumulate(acc10,a1,b0,acc10);
        simdgroup_multiply_accumulate(acc11,a1,b1,acc11);
    }
    threadgroup float tail[4*256];
    if(row+16<=m) {
        simdgroup_store(acc00,out+row*n+col,n);
        simdgroup_store(acc01,out+row*n+col+8,n);
        simdgroup_store(acc10,out+(row+8)*n+col,n);
        simdgroup_store(acc11,out+(row+8)*n+col+8,n);
    } else if(row<m) {
        threadgroup float *tile=tail+sg*256;
        simdgroup_store(acc00,tile,16);
        simdgroup_store(acc01,tile+8,16);
        simdgroup_store(acc10,tile+128,16);
        simdgroup_store(acc11,tile+136,16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=laneid;i<(m-row)*16;i+=32)
            out[(row+i/16)*n+col+i%16]=tile[i];
    }
}
