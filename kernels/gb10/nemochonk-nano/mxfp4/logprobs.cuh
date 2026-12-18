// SPDX-License-Identifier: AGPL-3.0-only
// One block per causal prediction. Return the log probability of the actual
// next token and the highest-scoring alternative without copying full logits.
extern "C" __global__ void nano_logprobs(const float *scores, const unsigned *targets,
                                        float *result, unsigned vocab) {
    const unsigned lane = threadIdx.x, row = blockIdx.x;
    const float *s = scores + (size_t)row * vocab;
    __shared__ float values[256];
    __shared__ unsigned ids[256];
    float best = -INFINITY;
    unsigned id = vocab;
    for (unsigned i=lane; i<vocab; i+=256) {
        if (s[i] > best) { best = s[i]; id = i; }
    }
    values[lane]=best;
    ids[lane]=id;
    __syncthreads();
    for (int stride=128; stride>0; stride>>=1) {
        if (lane < stride) {
            unsigned j=lane+stride;
            if (values[j]>values[lane] ||
                (values[j]==values[lane] && ids[j]<ids[lane])) {
                values[lane]=values[j]; ids[lane]=ids[j];
            }
        }
        __syncthreads();
    }
    float maximum=values[0];
    float subtotal=0.f;
    for (unsigned i=lane; i<vocab; i+=256) subtotal += expf(s[i]-maximum);
    float total=sum256(subtotal);
    if (!lane) {
        unsigned target=targets[row];
        float top=-logf(total);
        result[3*row]=target<vocab ? (s[target]-maximum)+top : top;
        result[3*row+1]=float(ids[0]);
        result[3*row+2]=top;
    }
}
