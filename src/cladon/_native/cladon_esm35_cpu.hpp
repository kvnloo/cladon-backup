#pragma once
// =================================================================================================
// Zero-PyTorch Native C++20 Multi-ISA CLADON-ESM35 Structural-Evolutionary Protein Encoder (v2)
// - Runtime-dispatched 12x32 AVX-512 BF16 (dpbf16_ps), Panel-Unpacked 12x32 AVX-512 FP32 FMA,
//   Panel-Unpacked 6x16 AVX2+F16C+FMA, & Portable Scalar
// - 2-pass L1-cache 4-query-row tiled 20-head Flash-RoPE Attention with 16-lane/8-lane SIMD exp
// - Two-level OpenMP parallelism (outer varlen pack + long-window tasks for large N; inner GEMM
//   panel & attention-head parallelism for small N) with 0.0 batch-composition drift
// =================================================================================================
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if !defined(CLADON_ESM_X86)
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define CLADON_ESM_X86 1
#else
#define CLADON_ESM_X86 0
#endif
#endif
#if CLADON_ESM_X86
#include <immintrin.h>
#define CLADON_ESM_AVX512_BF16 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,avx2,fma,f16c"))) static
#define CLADON_ESM_AVX512      __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c"))) static
#define CLADON_ESM_AVX2        __attribute__((target("avx2,fma,f16c"))) static
#else
#define CLADON_ESM_AVX512_BF16 static
#define CLADON_ESM_AVX512      static
#define CLADON_ESM_AVX2        static
#endif

namespace cladon {
namespace esm35_cpu {

using std::vector;

static constexpr int N_LAYERS   = 12;
static constexpr int D_HID      = 480;
static constexpr int N_HEADS    = 20;
static constexpr int D_HEAD     = 24;
static constexpr int D_QKV      = 1440;
static constexpr int D_FFN      = 1920;
static constexpr int D_PROJ     = 256;
static constexpr int D_OUT20    = 20;
static constexpr int N_VOCAB    = 33;
static constexpr int MAX_WIN    = 1022;
static constexpr int WIN_STRIDE = 768;
static constexpr int MAX_SEQ    = 1024;

static constexpr uint8_t AA_TO_ESM[21] = {
    5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19, 24
};

static inline int detect_isa() {
#if CLADON_ESM_X86
    static const int lv = [] {
        const bool has_avx2 = __builtin_cpu_supports("avx2")
                           && __builtin_cpu_supports("fma")
                           && __builtin_cpu_supports("f16c");
        if (!has_avx2) return 1;
        const bool has_512 = __builtin_cpu_supports("avx512f")
                          && __builtin_cpu_supports("avx512bw")
                          && __builtin_cpu_supports("avx512vl")
                          && __builtin_cpu_supports("avx512dq");
        if (!has_512) return 3;
        if (__builtin_cpu_supports("avx512bf16")) return 5;
        return 4;
    }();
    return lv;
#else
    return 1;
#endif
}

static inline float fp16_to_fp32_scalar(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline uint16_t fp32_to_fp16_scalar(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(uint32_t));
    const uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x007FFFFFu;
    if (((b >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t odd_bit  = (mant >> shift) & 1u;
        return (uint16_t)(sign | ((mant + half_bit - 1u + odd_bit) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    mant += 0x00000FFFu + ((mant >> 13) & 1u);
    if (mant & 0x00800000u) {
        mant = 0;
        if (++exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(uint32_t));
    if (((b >> 23) & 0xFFu) == 0xFFu && (b & 0x007FFFFFu) != 0) return (uint16_t)((b >> 16) | 0x0040u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}

template <class T>
struct AlignedVec {
    T* ptr = nullptr;
    size_t sz = 0;
    AlignedVec() = default;
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : ptr(o.ptr), sz(o.sz) { o.ptr = nullptr; o.sz = 0; }
    static void free_aligned(T* p) noexcept {
        if (p) ::operator delete(p, std::align_val_t{64});
    }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        if (this != &o) { free_aligned(ptr); ptr = o.ptr; sz = o.sz; o.ptr = nullptr; o.sz = 0; }
        return *this;
    }
    ~AlignedVec() { free_aligned(ptr); }
    void resize(size_t n) {
        if (n <= sz) return;
        free_aligned(ptr);
        ptr = nullptr;
        sz = 0;
        size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        ptr = static_cast<T*>(::operator new(bytes, std::align_val_t{64}));
        sz = n;
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
};

struct PackedLinear {
    int N = 0, K = 0;
    AlignedVec<uint16_t> w_f16;
    AlignedVec<uint32_t> w_bf16;
    vector<float> bias;

    void pack_from_rowmajor_f16(int n_out, int k_in, const uint16_t* src_w, const float* src_b, bool pack_bf16) {
        N = n_out; K = k_in;
        bias.assign(src_b, src_b + n_out);
        w_f16.resize((size_t)N * (size_t)K);
        uint16_t* dst16 = w_f16.data();
        for (int nb = 0; nb < N; nb += 32) {
            uint16_t* blk = dst16 + (size_t)nb * K;
            for (int k = 0; k < K; ++k)
                for (int r = 0; r < 32; ++r) blk[(size_t)k * 32 + r] = src_w[(size_t)(nb + r) * K + k];
        }
        if (pack_bf16) {
            const int K2 = K / 2;
            w_bf16.resize((size_t)N * (size_t)K2);
            uint32_t* dst_bf = w_bf16.data();
            for (int nb = 0; nb < N; nb += 32) {
                uint32_t* blk = dst_bf + (size_t)nb * K2;
                for (int p = 0; p < K2; ++p) {
                    const int k0 = 2 * p, k1 = 2 * p + 1;
                    for (int r = 0; r < 32; ++r) {
                        const uint16_t b0 = fp32_to_bf16_rne(fp16_to_fp32_scalar(src_w[(size_t)(nb + r) * K + k0]));
                        const uint16_t b1 = fp32_to_bf16_rne(fp16_to_fp32_scalar(src_w[(size_t)(nb + r) * K + k1]));
                        blk[(size_t)p * 32 + r] = (uint32_t)b0 | ((uint32_t)b1 << 16);
                    }
                }
            }
        }
    }
};

struct LayerWeights {
    vector<float> ln1_w, ln1_b;
    PackedLinear qkv, out;
    vector<float> ln2_w, ln2_b;
    PackedLinear fc1, fc2;
};

struct ESM35Model {
    bool ready = false, has_bf16_packed = false;
    vector<float> word_emb_scaled, rope_cos, rope_sin;
    std::array<LayerWeights, N_LAYERS> layers;
    vector<float> final_ln_w, final_ln_b;
    PackedLinear h3_0, hp_0;
    vector<float> h3_2_w, h3_2_b, hp_2_w, hp_2_b;
    std::array<float, 65536> f16_lut{};
};

inline std::shared_ptr<const ESM35Model>& global_model_ptr() { static std::shared_ptr<const ESM35Model> p; return p; }
inline std::mutex& global_model_mutex() { static std::mutex mu; return mu; }
static inline float exact_gelu_scalar(float x) { return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f)); }

#if CLADON_ESM_X86
CLADON_ESM_AVX512 __m512 fast_exp512(__m512 x_in) {
    const __m512 hi = _mm512_set1_ps(80.0f), lo = _mm512_set1_ps(-87.0f);
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f), ln2_lo = _mm512_set1_ps(1.4286068203094172e-6f);
    const __m512 c0 = _mm512_set1_ps(1.9875691500e-4f), c1 = _mm512_set1_ps(1.3981999507e-3f);
    const __m512 c2 = _mm512_set1_ps(8.3334519073e-3f), c3 = _mm512_set1_ps(4.1665795894e-2f);
    const __m512 c4 = _mm512_set1_ps(1.6666665459e-1f), half = _mm512_set1_ps(0.5f), one = _mm512_set1_ps(1.0f);
    const __mmask16 keep = _mm512_cmp_ps_mask(x_in, lo, _CMP_GE_OQ);
    const __m512 x = _mm512_max_ps(_mm512_min_ps(x_in, hi), lo);
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, x));
    __m512 p = _mm512_fmadd_ps(c0, r, c1);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c4);
    p = _mm512_fmadd_ps(p, r, half);
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, one));
    return _mm512_maskz_mov_ps(keep, _mm512_scalef_ps(p, kf));
}

CLADON_ESM_AVX2 __m256 fast_exp256(__m256 x_in) {
    const __m256 hi = _mm256_set1_ps(80.0f), lo = _mm256_set1_ps(-87.0f);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f), ln2_lo = _mm256_set1_ps(1.4286068203094172e-6f);
    const __m256 c0 = _mm256_set1_ps(1.9875691500e-4f), c1 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 c2 = _mm256_set1_ps(8.3334519073e-3f), c3 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 c4 = _mm256_set1_ps(1.6666665459e-1f), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f);
    const __m256 keep = _mm256_cmp_ps(x_in, lo, _CMP_GE_OQ);
    const __m256 x = _mm256_max_ps(_mm256_min_ps(x_in, hi), lo);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, x));
    __m256 p = _mm256_fmadd_ps(c0, r, c1);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, half);
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
    const __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    return _mm256_and_ps(keep, _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23))));
}

CLADON_ESM_AVX512 void gelu_range_avx512(float* data, size_t i0, size_t i1) {
    const __m512 inv_sqrt2 = _mm512_set1_ps(0.7071067811865475244f);
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 abs_mask  = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 z_cap = _mm512_set1_ps(9.0f), p_c = _mm512_set1_ps(0.3275911f);
    const __m512 one = _mm512_set1_ps(1.0f), half = _mm512_set1_ps(0.5f);
    const __m512 a1 = _mm512_set1_ps(0.254829592f), a2 = _mm512_set1_ps(-0.284496736f);
    const __m512 a3 = _mm512_set1_ps(1.421413741f), a4 = _mm512_set1_ps(-1.453152027f), a5 = _mm512_set1_ps(1.061405429f);
    size_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        const __m512 x = _mm512_loadu_ps(data + i);
        const __m512 z = _mm512_mul_ps(x, inv_sqrt2);
        const __m512 sgn = _mm512_and_ps(z, sign_mask);
        const __m512 az = _mm512_min_ps(_mm512_and_ps(z, abs_mask), z_cap);
        const __m512 t = _mm512_div_ps(one, _mm512_fmadd_ps(p_c, az, one));
        __m512 poly = _mm512_fmadd_ps(a5, t, a4);
        poly = _mm512_fmadd_ps(poly, t, a3);
        poly = _mm512_fmadd_ps(poly, t, a2);
        poly = _mm512_fmadd_ps(poly, t, a1);
        poly = _mm512_mul_ps(poly, t);
        const __m512 exp_val = fast_exp512(_mm512_fnmadd_ps(az, az, _mm512_setzero_ps()));
        const __m512 erf_z = _mm512_or_ps(_mm512_fnmadd_ps(poly, exp_val, one), sgn);
        _mm512_storeu_ps(data + i, _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(one, erf_z)));
    }
    for (; i < i1; ++i) data[i] = exact_gelu_scalar(data[i]);
}

CLADON_ESM_AVX2 void gelu_range_avx2(float* data, size_t i0, size_t i1) {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 z_cap = _mm256_set1_ps(9.0f), p_c = _mm256_set1_ps(0.3275911f);
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f);
    const __m256 a1 = _mm256_set1_ps(0.254829592f), a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 a3 = _mm256_set1_ps(1.421413741f), a4 = _mm256_set1_ps(-1.453152027f), a5 = _mm256_set1_ps(1.061405429f);
    size_t i = i0;
    for (; i + 8 <= i1; i += 8) {
        const __m256 x = _mm256_loadu_ps(data + i);
        const __m256 z = _mm256_mul_ps(x, inv_sqrt2);
        const __m256 sgn = _mm256_and_ps(z, sign_mask);
        const __m256 az = _mm256_min_ps(_mm256_and_ps(z, abs_mask), z_cap);
        const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p_c, az, one));
        __m256 poly = _mm256_fmadd_ps(a5, t, a4);
        poly = _mm256_fmadd_ps(poly, t, a3);
        poly = _mm256_fmadd_ps(poly, t, a2);
        poly = _mm256_fmadd_ps(poly, t, a1);
        poly = _mm256_mul_ps(poly, t);
        const __m256 exp_val = fast_exp256(_mm256_fnmadd_ps(az, az, _mm256_setzero_ps()));
        const __m256 erf_z = _mm256_or_ps(_mm256_fnmadd_ps(poly, exp_val, one), sgn);
        _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf_z)));
    }
    for (; i < i1; ++i) data[i] = exact_gelu_scalar(data[i]);
}

CLADON_ESM_AVX512 void layernorm_480_avx512(const float* x, float* out, int m0, int m1, const float* w, const float* b) {
    const float invD = 1.0f / (float)D_HID;
    for (int m = m0; m < m1; ++m) {
        const float* xr = x + (size_t)m * D_HID;
        float* yr = out + (size_t)m * D_HID;
        __m512 s1 = _mm512_setzero_ps();
        for (int d = 0; d < D_HID; d += 16) s1 = _mm512_add_ps(s1, _mm512_loadu_ps(xr + d));
        const float mean = _mm512_reduce_add_ps(s1) * invD;
        const __m512 vmean = _mm512_set1_ps(mean);
        __m512 s2 = _mm512_setzero_ps();
        for (int d = 0; d < D_HID; d += 16) {
            const __m512 df = _mm512_sub_ps(_mm512_loadu_ps(xr + d), vmean);
            s2 = _mm512_fmadd_ps(df, df, s2);
        }
        const float rstd = 1.0f / std::sqrt(_mm512_reduce_add_ps(s2) * invD + 1e-5f);
        const __m512 vrstd = _mm512_set1_ps(rstd);
        for (int d = 0; d < D_HID; d += 16) {
            const __m512 nrm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xr + d), vmean), vrstd);
            _mm512_storeu_ps(yr + d, _mm512_fmadd_ps(nrm, _mm512_loadu_ps(w + d), _mm512_loadu_ps(b + d)));
        }
    }
}
#endif

static inline void gelu_range(float* data, size_t i0, size_t i1, int isa) {
#if CLADON_ESM_X86
    if (isa >= 4) { gelu_range_avx512(data, i0, i1); return; }
    if (isa == 3) { gelu_range_avx2(data, i0, i1); return; }
#else
    (void)isa;
#endif
    for (size_t i = i0; i < i1; ++i) data[i] = exact_gelu_scalar(data[i]);
}

static inline void layernorm_480_range(const float* x, float* out, int m0, int m1, const float* w, const float* b, int isa) {
#if CLADON_ESM_X86
    if (isa >= 4) { layernorm_480_avx512(x, out, m0, m1, w, b); return; }
#else
    (void)isa;
#endif
    const float invD = 1.0f / (float)D_HID;
    for (int m = m0; m < m1; ++m) {
        const float* xr = x + (size_t)m * D_HID;
        float* yr = out + (size_t)m * D_HID;
        double sum = 0.0;
        for (int d = 0; d < D_HID; ++d) sum += (double)xr[d];
        const float mean = (float)(sum * (double)invD);
        double sq = 0.0;
        for (int d = 0; d < D_HID; ++d) { const double df = (double)xr[d] - (double)mean; sq += df * df; }
        const float rstd = 1.0f / std::sqrt((float)(sq * (double)invD) + 1e-5f);
        for (int d = 0; d < D_HID; ++d) yr[d] = ((xr[d] - mean) * rstd) * w[d] + b[d];
    }
}

// =================================================================================================
// 12x32 Register-Tiled Panel-Unpacked GEMM (nb in [nb_begin, nb_end), step 32):
// Zero inner-loop FP16->FP32 conversion (`w_panel_f32 [K x 32]` unpacked ONCE per 32-col panel!)
// =================================================================================================
#if CLADON_ESM_X86
CLADON_ESM_AVX512_BF16 void pack_x_bf16_avx512(const float* X, int M, int K, uint32_t* x_bf16_buf) {
    const int K2 = K / 2;
    for (int m = 0; m < M; ++m) {
        const float* xr = X + (size_t)m * K;
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(x_bf16_buf + (size_t)m * K2);
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const __m512bh pb = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(xr + k + 16), _mm512_loadu_ps(xr + k));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst16 + k), (__m512i)pb);
        }
        for (; k + 16 <= K; k += 16) {
            const __m256bh pb = _mm512_cvtneps_pbh(_mm512_loadu_ps(xr + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst16 + k), (__m256i)pb);
        }
    }
}

CLADON_ESM_AVX512_BF16 void gemm_panels_avx512_bf16(
    const uint32_t* x_bf16_buf, int M, const PackedLinear& lin, float* Y, bool add_res, int nb0, int nb1
) {
    const int N = lin.N, K2 = lin.K / 2;
    const uint32_t* Wb = lin.w_bf16.data();
    const float* bias = lin.bias.data();

    for (int nb = nb0; nb < nb1; nb += 32) {
        const uint32_t* wp_base = Wb + (size_t)nb * K2;
        const __m512 b0 = _mm512_loadu_ps(bias + nb);
        const __m512 b1 = _mm512_loadu_ps(bias + nb + 16);

        int m = 0;
        for (; m + 12 <= M; m += 12) {
            __m512 c0[12], c1[12];
            for (int r = 0; r < 12; ++r) { c0[r] = b0; c1[r] = b1; }
            for (int p = 0; p < K2; ++p) {
                const __m512bh w0 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(wp_base + (size_t)p * 32));
                const __m512bh w1 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(wp_base + (size_t)p * 32 + 16));
                for (int r = 0; r < 12; ++r) {
                    const __m512bh ar = (__m512bh)_mm512_set1_epi32((int)x_bf16_buf[(size_t)(m + r) * K2 + p]);
                    c0[r] = _mm512_dpbf16_ps(c0[r], ar, w0);
                    c1[r] = _mm512_dpbf16_ps(c1[r], ar, w1);
                }
            }
            for (int r = 0; r < 12; ++r) {
                float* yr = Y + (size_t)(m + r) * N + nb;
                __m512 v0 = c0[r], v1 = c1[r];
                if (add_res) { v0 = _mm512_add_ps(v0, _mm512_loadu_ps(yr)); v1 = _mm512_add_ps(v1, _mm512_loadu_ps(yr + 16)); }
                _mm512_storeu_ps(yr, v0); _mm512_storeu_ps(yr + 16, v1);
            }
        }
        for (; m < M; ++m) {
            __m512 c0 = b0, c1 = b1;
            const uint32_t* xm = x_bf16_buf + (size_t)m * K2;
            for (int p = 0; p < K2; ++p) {
                const __m512bh w0 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(wp_base + (size_t)p * 32));
                const __m512bh w1 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(wp_base + (size_t)p * 32 + 16));
                const __m512bh ar = (__m512bh)_mm512_set1_epi32((int)xm[p]);
                c0 = _mm512_dpbf16_ps(c0, ar, w0); c1 = _mm512_dpbf16_ps(c1, ar, w1);
            }
            float* yr = Y + (size_t)m * N + nb;
            if (add_res) { c0 = _mm512_add_ps(c0, _mm512_loadu_ps(yr)); c1 = _mm512_add_ps(c1, _mm512_loadu_ps(yr + 16)); }
            _mm512_storeu_ps(yr, c0); _mm512_storeu_ps(yr + 16, c1);
        }
    }
}

CLADON_ESM_AVX512 void gemm_panels_avx512_f16(
    const float* X, int M, const PackedLinear& lin, float* Y, bool add_res, int nb0, int nb1, float* w_panel_f32
) {
    const int N = lin.N, K = lin.K;
    const uint16_t* W16 = lin.w_f16.data();
    const float* bias = lin.bias.data();

    for (int nb = nb0; nb < nb1; nb += 32) {
        const uint16_t* wp_base = W16 + (size_t)nb * K;
        // Unpack [K x 32] FP16 -> FP32 ONCE into L2-resident w_panel_f32 (eliminating 64x redundant Port-5 vcvtph2ps!)
        for (int k = 0; k < K; ++k) {
            const uint16_t* wk = wp_base + (size_t)k * 32;
            _mm512_store_ps(w_panel_f32 + (size_t)k * 32,      _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(wk))));
            _mm512_store_ps(w_panel_f32 + (size_t)k * 32 + 16, _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 16))));
        }
        const __m512 b0 = _mm512_loadu_ps(bias + nb);
        const __m512 b1 = _mm512_loadu_ps(bias + nb + 16);

        int m = 0;
        for (; m + 12 <= M; m += 12) {
            __m512 c0[12], c1[12];
            for (int r = 0; r < 12; ++r) { c0[r] = b0; c1[r] = b1; }
            for (int k = 0; k < K; ++k) {
                const __m512 w0 = _mm512_load_ps(w_panel_f32 + (size_t)k * 32);
                const __m512 w1 = _mm512_load_ps(w_panel_f32 + (size_t)k * 32 + 16);
                for (int r = 0; r < 12; ++r) {
                    const __m512 ar = _mm512_set1_ps(X[(size_t)(m + r) * K + k]);
                    c0[r] = _mm512_fmadd_ps(ar, w0, c0[r]);
                    c1[r] = _mm512_fmadd_ps(ar, w1, c1[r]);
                }
            }
            for (int r = 0; r < 12; ++r) {
                float* yr = Y + (size_t)(m + r) * N + nb;
                __m512 v0 = c0[r], v1 = c1[r];
                if (add_res) { v0 = _mm512_add_ps(v0, _mm512_loadu_ps(yr)); v1 = _mm512_add_ps(v1, _mm512_loadu_ps(yr + 16)); }
                _mm512_storeu_ps(yr, v0); _mm512_storeu_ps(yr + 16, v1);
            }
        }
        for (; m < M; ++m) {
            __m512 c0 = b0, c1 = b1;
            const float* xm = X + (size_t)m * K;
            for (int k = 0; k < K; ++k) {
                const __m512 w0 = _mm512_load_ps(w_panel_f32 + (size_t)k * 32);
                const __m512 w1 = _mm512_load_ps(w_panel_f32 + (size_t)k * 32 + 16);
                const __m512 ar = _mm512_set1_ps(xm[k]);
                c0 = _mm512_fmadd_ps(ar, w0, c0); c1 = _mm512_fmadd_ps(ar, w1, c1);
            }
            float* yr = Y + (size_t)m * N + nb;
            if (add_res) { c0 = _mm512_add_ps(c0, _mm512_loadu_ps(yr)); c1 = _mm512_add_ps(c1, _mm512_loadu_ps(yr + 16)); }
            _mm512_storeu_ps(yr, c0); _mm512_storeu_ps(yr + 16, c1);
        }
    }
}

CLADON_ESM_AVX2 void gemm_panels_avx2_f16(
    const float* X, int M, const PackedLinear& lin, float* Y, bool add_res, int nb0, int nb1, float* w_panel_f32
) {
    const int N = lin.N, K = lin.K;
    const uint16_t* W16 = lin.w_f16.data();
    const float* bias = lin.bias.data();

    for (int nb = nb0; nb < nb1; nb += 32) {
        const uint16_t* wp_base = W16 + (size_t)nb * K;
        for (int k = 0; k < K; ++k) {
            const uint16_t* wk = wp_base + (size_t)k * 32;
            _mm256_store_ps(w_panel_f32 + (size_t)k * 32 + 0,  _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(wk + 0))));
            _mm256_store_ps(w_panel_f32 + (size_t)k * 32 + 8,  _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(wk + 8))));
            _mm256_store_ps(w_panel_f32 + (size_t)k * 32 + 16, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(wk + 16))));
            _mm256_store_ps(w_panel_f32 + (size_t)k * 32 + 24, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(wk + 24))));
        }
        for (int half = 0; half < 2; ++half) {
            const int col = nb + half * 16, w_off = half * 16;
            const __m256 b0 = _mm256_loadu_ps(bias + col), b1 = _mm256_loadu_ps(bias + col + 8);
            int m = 0;
            for (; m + 6 <= M; m += 6) {
                __m256 c0[6], c1[6];
                for (int r = 0; r < 6; ++r) { c0[r] = b0; c1[r] = b1; }
                for (int k = 0; k < K; ++k) {
                    const __m256 w0 = _mm256_load_ps(w_panel_f32 + (size_t)k * 32 + w_off);
                    const __m256 w1 = _mm256_load_ps(w_panel_f32 + (size_t)k * 32 + w_off + 8);
                    for (int r = 0; r < 6; ++r) {
                        const __m256 ar = _mm256_set1_ps(X[(size_t)(m + r) * K + k]);
                        c0[r] = _mm256_fmadd_ps(ar, w0, c0[r]);
                        c1[r] = _mm256_fmadd_ps(ar, w1, c1[r]);
                    }
                }
                for (int r = 0; r < 6; ++r) {
                    float* yr = Y + (size_t)(m + r) * N + col;
                    __m256 v0 = c0[r], v1 = c1[r];
                    if (add_res) { v0 = _mm256_add_ps(v0, _mm256_loadu_ps(yr)); v1 = _mm256_add_ps(v1, _mm256_loadu_ps(yr + 8)); }
                    _mm256_storeu_ps(yr, v0); _mm256_storeu_ps(yr + 8, v1);
                }
            }
            for (; m < M; ++m) {
                __m256 c0 = b0, c1 = b1;
                const float* xm = X + (size_t)m * K;
                for (int k = 0; k < K; ++k) {
                    const __m256 w0 = _mm256_load_ps(w_panel_f32 + (size_t)k * 32 + w_off);
                    const __m256 w1 = _mm256_load_ps(w_panel_f32 + (size_t)k * 32 + w_off + 8);
                    const __m256 ar = _mm256_set1_ps(xm[k]);
                    c0 = _mm256_fmadd_ps(ar, w0, c0); c1 = _mm256_fmadd_ps(ar, w1, c1);
                }
                float* yr = Y + (size_t)m * N + col;
                if (add_res) { c0 = _mm256_add_ps(c0, _mm256_loadu_ps(yr)); c1 = _mm256_add_ps(c1, _mm256_loadu_ps(yr + 8)); }
                _mm256_storeu_ps(yr, c0); _mm256_storeu_ps(yr + 8, c1);
            }
        }
    }
}
#endif

static void gemm_panels_scalar_f16(
    const float* X, int M, const PackedLinear& lin, float* Y, bool add_res, int nb0, int nb1, const float* lut
) {
    const int N = lin.N, K = lin.K;
    const uint16_t* W16 = lin.w_f16.data();
    const float* bias = lin.bias.data();
    for (int nb = nb0; nb < nb1; nb += 32) {
        const uint16_t* wp_base = W16 + (size_t)nb * K;
        for (int m = 0; m < M; ++m) {
            float acc[32];
            for (int r = 0; r < 32; ++r) acc[r] = bias[nb + r];
            const float* xm = X + (size_t)m * K;
            for (int k = 0; k < K; ++k) {
                const float xv = xm[k];
                const uint16_t* wk = wp_base + (size_t)k * 32;
                for (int r = 0; r < 32; ++r) acc[r] += xv * lut[wk[r]];
            }
            float* yr = Y + (size_t)m * N + nb;
            if (add_res) for (int r = 0; r < 32; ++r) yr[r] += acc[r];
            else         for (int r = 0; r < 32; ++r) yr[r]  = acc[r];
        }
    }
}

// =================================================================================================
// 2-Pass L1-Cache 4-Query-Row Tiled Flash-RoPE Attention with Vectorized SIMD Softmax (0 scalar exp!)
// =================================================================================================
#if CLADON_ESM_X86
CLADON_ESM_AVX2 void flash_rope_head_avx2_fast(
    const float* q_h, const float* k_h, const float* v_h, int S, float* attn_out, int h_off, float* sc_buf
) {
    const int S8 = (S + 7) / 8 * 8;
    int i = 0;
    for (; i + 4 <= S; i += 4) {
        const __m256 q00 = _mm256_loadu_ps(q_h + (size_t)(i + 0) * 24 + 0),  q01 = _mm256_loadu_ps(q_h + (size_t)(i + 0) * 24 + 8),  q02 = _mm256_loadu_ps(q_h + (size_t)(i + 0) * 24 + 16);
        const __m256 q10 = _mm256_loadu_ps(q_h + (size_t)(i + 1) * 24 + 0),  q11 = _mm256_loadu_ps(q_h + (size_t)(i + 1) * 24 + 8),  q12 = _mm256_loadu_ps(q_h + (size_t)(i + 1) * 24 + 16);
        const __m256 q20 = _mm256_loadu_ps(q_h + (size_t)(i + 2) * 24 + 0),  q21 = _mm256_loadu_ps(q_h + (size_t)(i + 2) * 24 + 8),  q22 = _mm256_loadu_ps(q_h + (size_t)(i + 2) * 24 + 16);
        const __m256 q30 = _mm256_loadu_ps(q_h + (size_t)(i + 3) * 24 + 0),  q31 = _mm256_loadu_ps(q_h + (size_t)(i + 3) * 24 + 8),  q32 = _mm256_loadu_ps(q_h + (size_t)(i + 3) * 24 + 16);

        float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        for (int j = 0; j < S; ++j) {
            const float* kj = k_h + (size_t)j * 24;
            const __m256 k0 = _mm256_loadu_ps(kj + 0), k1 = _mm256_loadu_ps(kj + 8), k2 = _mm256_loadu_ps(kj + 16);
            const __m256 d0 = _mm256_fmadd_ps(q02, k2, _mm256_fmadd_ps(q01, k1, _mm256_mul_ps(q00, k0)));
            const __m256 d1 = _mm256_fmadd_ps(q12, k2, _mm256_fmadd_ps(q11, k1, _mm256_mul_ps(q10, k0)));
            const __m256 d2 = _mm256_fmadd_ps(q22, k2, _mm256_fmadd_ps(q21, k1, _mm256_mul_ps(q20, k0)));
            const __m256 d3 = _mm256_fmadd_ps(q32, k2, _mm256_fmadd_ps(q31, k1, _mm256_mul_ps(q30, k0)));
            // 4-way horizontal transpose-reduce of d0..d3 into 1 __m128!
            const __m256 t01 = _mm256_hadd_ps(d0, d1);
            const __m256 t23 = _mm256_hadd_ps(d2, d3);
            const __m256 t   = _mm256_hadd_ps(t01, t23);
            const __m128 s4  = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
            alignas(16) float sv[4];
            _mm_store_ps(sv, s4);
            for (int r = 0; r < 4; ++r) {
                sc_buf[r * S8 + j] = sv[r];
                if (sv[r] > mx[r]) mx[r] = sv[r];
            }
        }
        for (int r = 0; r < 4; ++r) {
            float* sr = sc_buf + r * S8;
            for (int j = S; j < S8; ++j) sr[j] = -1e30f;
            const __m256 vmx = _mm256_set1_ps(mx[r]);
            __m256 vsum = _mm256_setzero_ps();
            for (int j = 0; j < S8; j += 8) {
                const __m256 e = fast_exp256(_mm256_sub_ps(_mm256_load_ps(sr + j), vmx));
                _mm256_store_ps(sr + j, e);
                vsum = _mm256_add_ps(vsum, e);
            }
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl));
            sl = _mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1));
            const __m256 vinv = _mm256_set1_ps(1.0f / _mm_cvtss_f32(sl));
            for (int j = 0; j < S8; j += 8) _mm256_store_ps(sr + j, _mm256_mul_ps(_mm256_load_ps(sr + j), vinv));
        }
        __m256 o00 = _mm256_setzero_ps(), o01 = _mm256_setzero_ps(), o02 = _mm256_setzero_ps();
        __m256 o10 = _mm256_setzero_ps(), o11 = _mm256_setzero_ps(), o12 = _mm256_setzero_ps();
        __m256 o20 = _mm256_setzero_ps(), o21 = _mm256_setzero_ps(), o22 = _mm256_setzero_ps();
        __m256 o30 = _mm256_setzero_ps(), o31 = _mm256_setzero_ps(), o32 = _mm256_setzero_ps();
        for (int j = 0; j < S; ++j) {
            const float* vj = v_h + (size_t)j * 24;
            const __m256 v0 = _mm256_loadu_ps(vj + 0), v1 = _mm256_loadu_ps(vj + 8), v2 = _mm256_loadu_ps(vj + 16);
            const __m256 w0 = _mm256_set1_ps(sc_buf[0 * S8 + j]); o00 = _mm256_fmadd_ps(w0, v0, o00); o01 = _mm256_fmadd_ps(w0, v1, o01); o02 = _mm256_fmadd_ps(w0, v2, o02);
            const __m256 w1 = _mm256_set1_ps(sc_buf[1 * S8 + j]); o10 = _mm256_fmadd_ps(w1, v0, o10); o11 = _mm256_fmadd_ps(w1, v1, o11); o12 = _mm256_fmadd_ps(w1, v2, o12);
            const __m256 w2 = _mm256_set1_ps(sc_buf[2 * S8 + j]); o20 = _mm256_fmadd_ps(w2, v0, o20); o21 = _mm256_fmadd_ps(w2, v1, o21); o22 = _mm256_fmadd_ps(w2, v2, o22);
            const __m256 w3 = _mm256_set1_ps(sc_buf[3 * S8 + j]); o30 = _mm256_fmadd_ps(w3, v0, o30); o31 = _mm256_fmadd_ps(w3, v1, o31); o32 = _mm256_fmadd_ps(w3, v2, o32);
        }
        float* d0 = attn_out + (size_t)(i + 0) * D_HID + h_off; _mm256_storeu_ps(d0, o00); _mm256_storeu_ps(d0 + 8, o01); _mm256_storeu_ps(d0 + 16, o02);
        float* d1 = attn_out + (size_t)(i + 1) * D_HID + h_off; _mm256_storeu_ps(d1, o10); _mm256_storeu_ps(d1 + 8, o11); _mm256_storeu_ps(d1 + 16, o12);
        float* d2 = attn_out + (size_t)(i + 2) * D_HID + h_off; _mm256_storeu_ps(d2, o20); _mm256_storeu_ps(d2 + 8, o21); _mm256_storeu_ps(d2 + 16, o22);
        float* d3 = attn_out + (size_t)(i + 3) * D_HID + h_off; _mm256_storeu_ps(d3, o30); _mm256_storeu_ps(d3 + 8, o31); _mm256_storeu_ps(d3 + 16, o32);
    }
    for (; i < S; ++i) {
        const float* qi = q_h + (size_t)i * 24;
        const __m256 q0 = _mm256_loadu_ps(qi), q1 = _mm256_loadu_ps(qi + 8), q2 = _mm256_loadu_ps(qi + 16);
        float mx = -1e30f;
        for (int j = 0; j < S; ++j) {
            const float* kj = k_h + (size_t)j * 24;
            const __m256 d = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kj + 16), _mm256_fmadd_ps(q1, _mm256_loadu_ps(kj + 8), _mm256_mul_ps(q0, _mm256_loadu_ps(kj))));
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(d), _mm256_extractf128_ps(d, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl));
            sl = _mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1));
            const float sv = _mm_cvtss_f32(sl);
            sc_buf[j] = sv;
            if (sv > mx) mx = sv;
        }
        for (int j = S; j < S8; ++j) sc_buf[j] = -1e30f;
        const __m256 vmx = _mm256_set1_ps(mx);
        __m256 vsum = _mm256_setzero_ps();
        for (int j = 0; j < S8; j += 8) {
            const __m256 e = fast_exp256(_mm256_sub_ps(_mm256_load_ps(sc_buf + j), vmx));
            _mm256_store_ps(sc_buf + j, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        __m128 sl = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
        sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl));
        sl = _mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1));
        const float inv = 1.0f / _mm_cvtss_f32(sl);
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps();
        for (int j = 0; j < S; ++j) {
            const float* vj = v_h + (size_t)j * 24;
            const __m256 vw = _mm256_set1_ps(sc_buf[j] * inv);
            o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj), o0);
            o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 8), o1);
            o2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 16), o2);
        }
        float* dst = attn_out + (size_t)i * D_HID + h_off;
        _mm256_storeu_ps(dst, o0); _mm256_storeu_ps(dst + 8, o1); _mm256_storeu_ps(dst + 16, o2);
    }
}
#endif

static void flash_rope_one_head(
    const float* qkv_seg, int S, int h, const float* rope_cos, const float* rope_sin,
    float* q_h, float* k_h, float* v_h, float* sc_buf, float* attn_out, int isa
) {
    static constexpr float SCALE = 0.20412414523193150818f;
    const int h_off = h * D_HEAD;
    for (int s = 0; s < S; ++s) {
        const float* row = qkv_seg + (size_t)s * D_QKV;
        const float* qs = row + h_off, *ks = row + D_HID + h_off, *vs = row + 2 * D_HID + h_off;
        const float* cs = rope_cos + (size_t)s * 12, *sn = rope_sin + (size_t)s * 12;
        float* qd = q_h + (size_t)s * D_HEAD, *kd = k_h + (size_t)s * D_HEAD, *vd = v_h + (size_t)s * D_HEAD;
        for (int d = 0; d < 12; ++d) {
            const float c = cs[d], si = sn[d];
            const float q0 = qs[d], q1 = qs[d + 12], k0 = ks[d], k1 = ks[d + 12];
            qd[d] = (q0 * c - q1 * si) * SCALE; qd[d + 12] = (q1 * c + q0 * si) * SCALE;
            kd[d] = k0 * c - k1 * si;           kd[d + 12] = k1 * c + k0 * si;
        }
        std::memcpy(vd, vs, D_HEAD * sizeof(float));
    }
#if CLADON_ESM_X86
    if (isa >= 3) {
        flash_rope_head_avx2_fast(q_h, k_h, v_h, S, attn_out, h_off, sc_buf);
        return;
    }
#else
    (void)isa; (void)sc_buf;
#endif
    for (int i = 0; i < S; ++i) {
        const float* qi = q_h + (size_t)i * D_HEAD;
        float out_v[D_HEAD] = {0.0f};
        float m_max = -std::numeric_limits<float>::infinity(), l_sum = 0.0f;
        for (int j = 0; j < S; ++j) {
            const float* kj = k_h + (size_t)j * D_HEAD;
            float sc = 0.0f;
            for (int d = 0; d < D_HEAD; ++d) sc += qi[d] * kj[d];
            float w_j;
            if (sc > m_max) {
                const float alpha = (m_max == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_max - sc);
                for (int d = 0; d < D_HEAD; ++d) out_v[d] *= alpha;
                l_sum = l_sum * alpha + 1.0f; m_max = sc; w_j = 1.0f;
            } else { w_j = std::exp(sc - m_max); l_sum += w_j; }
            const float* vj = v_h + (size_t)j * D_HEAD;
            for (int d = 0; d < D_HEAD; ++d) out_v[d] += w_j * vj[d];
        }
        const float inv_l = 1.0f / l_sum;
        float* dst = attn_out + (size_t)i * D_HID + h_off;
        for (int d = 0; d < D_HEAD; ++d) dst[d] = out_v[d] * inv_l;
    }
}

struct ThreadScratch {
    vector<float> x, ln, qkv, attn, ffn, h_int, proj;
    vector<uint32_t> x_bf;
    AlignedVec<float> w_panel; // [1920 * 32] = 245 KB 64-byte aligned L2 panel buffer
    AlignedVec<float> sc_buf;  // [4 * 1024]  = 16 KB 64-byte aligned L1 softmax buffer
    vector<float> q_h, k_h, v_h;

    void ensure(int M_cap, bool need_bf16 = false) {
        if ((int)(x.size() / D_HID) < M_cap) {
            x.resize((size_t)M_cap * D_HID);
            ln.resize((size_t)M_cap * D_HID);
            qkv.resize((size_t)M_cap * D_QKV);
            attn.resize((size_t)M_cap * D_HID);
            ffn.resize((size_t)M_cap * D_FFN);
            h_int.resize((size_t)M_cap * D_HID);
            proj.resize((size_t)M_cap * D_PROJ);
        }
        if (need_bf16 && (int)(x_bf.size() / (D_FFN / 2)) < M_cap) {
            x_bf.resize((size_t)M_cap * (D_FFN / 2));
        }
        if (w_panel.sz == 0) {
            w_panel.resize((size_t)D_FFN * 32);
            sc_buf.resize(4 * MAX_SEQ);
            q_h.resize((size_t)MAX_SEQ * D_HEAD);
            k_h.resize((size_t)MAX_SEQ * D_HEAD);
            v_h.resize((size_t)MAX_SEQ * D_HEAD);
        }
    }
    void maybe_shrink() {
        if (x.capacity() > (size_t)4096 * D_HID) {
            vector<float>().swap(x); vector<float>().swap(ln); vector<float>().swap(qkv);
            vector<float>().swap(attn); vector<float>().swap(ffn); vector<float>().swap(h_int);
            vector<float>().swap(proj); vector<uint32_t>().swap(x_bf);
        }
    }
};

static inline void dispatch_gemm_full(
    const float* X, int M, const PackedLinear& lin, float* Y, bool add_res,
    int isa, bool allow_bf16, ThreadScratch& sc, const float* lut
) {
#if CLADON_ESM_X86
    if (isa == 5 && allow_bf16 && lin.w_bf16.sz > 0) {
        pack_x_bf16_avx512(X, M, lin.K, sc.x_bf.data());
        gemm_panels_avx512_bf16(sc.x_bf.data(), M, lin, Y, add_res, 0, lin.N);
        return;
    }
    if (isa >= 4) { gemm_panels_avx512_f16(X, M, lin, Y, add_res, 0, lin.N, sc.w_panel.data()); return; }
    if (isa == 3) { gemm_panels_avx2_f16(X, M, lin, Y, add_res, 0, lin.N, sc.w_panel.data()); return; }
#else
    (void)isa; (void)allow_bf16; (void)sc;
#endif
    gemm_panels_scalar_f16(X, M, lin, Y, add_res, 0, lin.N, lut);
}

#if CLADON_ESM_X86
CLADON_ESM_AVX2 void project_head20_softmax_avx2(
    const float* H256, int L, const float* W20x256, const float* B20, float* out_prob
) {
    for (int i = 0; i < L; ++i) {
        const float* hr = H256 + (size_t)i * D_PROJ;
        alignas(32) float logits[24];
        float mx = -1e30f;
        for (int c = 0; c < D_OUT20; ++c) {
            const float* wc = W20x256 + (size_t)c * D_PROJ;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int d = 0; d < D_PROJ; d += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(hr + d + 0),  _mm256_loadu_ps(wc + d + 0),  a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(hr + d + 8),  _mm256_loadu_ps(wc + d + 8),  a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(hr + d + 16), _mm256_loadu_ps(wc + d + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(hr + d + 24), _mm256_loadu_ps(wc + d + 24), a3);
            }
            const __m256 s01 = _mm256_add_ps(a0, a1), s23 = _mm256_add_ps(a2, a3);
            const __m256 st  = _mm256_add_ps(s01, s23);
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(st), _mm256_extractf128_ps(st, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl));
            sl = _mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1));
            const float val = B20[c] + _mm_cvtss_f32(sl);
            logits[c] = val;
            if (val > mx) mx = val;
        }
        for (int c = D_OUT20; c < 24; ++c) logits[c] = -1e30f;
        const __m256 vmx = _mm256_set1_ps(mx);
        const __m256 e0 = fast_exp256(_mm256_sub_ps(_mm256_load_ps(logits + 0),  vmx));
        const __m256 e1 = fast_exp256(_mm256_sub_ps(_mm256_load_ps(logits + 8),  vmx));
        const __m256 e2 = fast_exp256(_mm256_sub_ps(_mm256_load_ps(logits + 16), vmx));
        _mm256_store_ps(logits + 0, e0);
        _mm256_store_ps(logits + 8, e1);
        _mm256_store_ps(logits + 16, e2);
        float esum = 0.0f;
        for (int c = 0; c < D_OUT20; ++c) esum += logits[c];
        const float inv = 1.0f / esum;
        float* pr = out_prob + (size_t)i * D_OUT20;
        for (int c = 0; c < D_OUT20; ++c) pr[c] = logits[c] * inv;
    }
}
#endif

static inline void project_head20_softmax(
    const float* H256, int L, const float* W20x256, const float* B20, float* out_prob, int isa
) {
#if CLADON_ESM_X86
    if (isa >= 3) {
        project_head20_softmax_avx2(H256, L, W20x256, B20, out_prob);
        return;
    }
#else
    (void)isa;
#endif
    for (int i = 0; i < L; ++i) {
        const float* hr = H256 + (size_t)i * D_PROJ;
        float logits[D_OUT20], mx = -1e30f;
        for (int c = 0; c < D_OUT20; ++c) {
            const float* wc = W20x256 + (size_t)c * D_PROJ;
            float s = B20[c];
            for (int d = 0; d < D_PROJ; ++d) s += hr[d] * wc[d];
            logits[c] = s; if (s > mx) mx = s;
        }
        float esum = 0.0f, *pr = out_prob + (size_t)i * D_OUT20;
        for (int c = 0; c < D_OUT20; ++c) { const float e = std::exp(logits[c] - mx); pr[c] = e; esum += e; }
        const float inv = 1.0f / esum;
        for (int c = 0; c < D_OUT20; ++c) pr[c] *= inv;
    }
}

// Single-thread varlen pack execution (used when outer loop already saturates OpenMP threads!)
static void run_varlen_pack(
    const ESM35Model& mdl, int n_segs, const int* seg_tok_offs, ThreadScratch& sc, int isa, bool allow_bf16
) {
    const int M_tot = seg_tok_offs[n_segs];
    const float* lut = mdl.f16_lut.data();
    for (int l = 0; l < N_LAYERS; ++l) {
        const LayerWeights& lw = mdl.layers[l];
        layernorm_480_range(sc.x.data(), sc.ln.data(), 0, M_tot, lw.ln1_w.data(), lw.ln1_b.data(), isa);
        dispatch_gemm_full(sc.ln.data(), M_tot, lw.qkv, sc.qkv.data(), false, isa, allow_bf16, sc, lut);
        for (int sg = 0; sg < n_segs; ++sg) {
            const int t0 = seg_tok_offs[sg], S = seg_tok_offs[sg + 1] - t0;
            for (int h = 0; h < N_HEADS; ++h) {
                flash_rope_one_head(
                    sc.qkv.data() + (size_t)t0 * D_QKV, S, h, mdl.rope_cos.data(), mdl.rope_sin.data(),
                    sc.q_h.data(), sc.k_h.data(), sc.v_h.data(), sc.sc_buf.data(),
                    sc.attn.data() + (size_t)t0 * D_HID, isa
                );
            }
        }
        dispatch_gemm_full(sc.attn.data(), M_tot, lw.out, sc.x.data(), true, isa, allow_bf16, sc, lut);
        layernorm_480_range(sc.x.data(), sc.ln.data(), 0, M_tot, lw.ln2_w.data(), lw.ln2_b.data(), isa);
        dispatch_gemm_full(sc.ln.data(), M_tot, lw.fc1, sc.ffn.data(), false, isa, allow_bf16, sc, lut);
        gelu_range(sc.ffn.data(), 0, (size_t)M_tot * D_FFN, isa);
        dispatch_gemm_full(sc.ffn.data(), M_tot, lw.fc2, sc.x.data(), true, isa, allow_bf16, sc, lut);
    }
    int r_pos = 0;
    for (int sg = 0; sg < n_segs; ++sg) {
        const int t0 = seg_tok_offs[sg], wl = (seg_tok_offs[sg + 1] - t0) - 2;
        if (wl > 0) {
            std::memcpy(sc.h_int.data() + (size_t)r_pos * D_HID, sc.x.data() + (size_t)(t0 + 1) * D_HID, (size_t)wl * D_HID * sizeof(float));
            r_pos += wl;
        }
    }
    if (r_pos > 0) layernorm_480_range(sc.h_int.data(), sc.h_int.data(), 0, r_pos, mdl.final_ln_w.data(), mdl.final_ln_b.data(), isa);
}

// Intra-pack OpenMP team execution: ONE persistent parallel region across all 12 layers, zero per-layer malloc/free!
static void run_varlen_pack_team(
    const ESM35Model& mdl, int n_segs, const int* seg_tok_offs, ThreadScratch& sh, int isa, bool allow_bf16
) {
    const int M_tot = seg_tok_offs[n_segs];
    const float* lut = mdl.f16_lut.data();
    const int tot_sh = n_segs * N_HEADS;
    int team_t = 1;
#ifdef _OPENMP
    team_t = std::max(1, omp_get_max_threads());
    if (M_tot < 512) team_t = std::min(team_t, 8);
#endif
    (void)team_t;

#ifdef _OPENMP
    #pragma omp parallel num_threads(team_t) if ((M_tot > 16 || tot_sh > 1) && team_t > 1)
#endif
    {
        static thread_local AlignedVec<float> tl_wp;
        static thread_local AlignedVec<float> tl_sc;
        static thread_local vector<float> tl_qh, tl_kh, tl_vh;
        if (tl_wp.sz == 0) {
            tl_wp.resize((size_t)D_FFN * 32);
            tl_sc.resize(4 * MAX_SEQ);
            tl_qh.resize((size_t)MAX_SEQ * D_HEAD);
            tl_kh.resize((size_t)MAX_SEQ * D_HEAD);
            tl_vh.resize((size_t)MAX_SEQ * D_HEAD);
        }

        auto team_gemm_in_parallel = [&](const float* X, int M, const PackedLinear& lin, float* Y, bool add_res) {
            const int n_pan = lin.N / 32;
#if CLADON_ESM_X86
            if (isa == 5 && allow_bf16 && lin.w_bf16.sz > 0) {
#ifdef _OPENMP
                #pragma omp single
#endif
                {
                    pack_x_bf16_avx512(X, M, lin.K, sh.x_bf.data());
                }
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int p = 0; p < n_pan; ++p)
                    gemm_panels_avx512_bf16(sh.x_bf.data(), M, lin, Y, add_res, p * 32, (p + 1) * 32);
                return;
            }
            if (isa >= 4) {
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int p = 0; p < n_pan; ++p)
                    gemm_panels_avx512_f16(X, M, lin, Y, add_res, p * 32, (p + 1) * 32, tl_wp.data());
                return;
            }
            if (isa == 3) {
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int p = 0; p < n_pan; ++p)
                    gemm_panels_avx2_f16(X, M, lin, Y, add_res, p * 32, (p + 1) * 32, tl_wp.data());
                return;
            }
#else
            (void)allow_bf16;
#endif
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int p = 0; p < n_pan; ++p)
                gemm_panels_scalar_f16(X, M, lin, Y, add_res, p * 32, (p + 1) * 32, lut);
        };

        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = std::max(1, omp_get_num_threads());
#endif
        const int m_lo = (M_tot * tid) / nth;
        const int m_hi = (M_tot * (tid + 1)) / nth;
        const size_t n_ffn = (size_t)M_tot * D_FFN;
        const size_t ffn_lo = (((n_ffn * (size_t)tid) / (size_t)nth) + 15) & ~size_t(15);
        const size_t ffn_hi = (tid + 1 == nth) ? n_ffn : std::min(n_ffn, (((n_ffn * (size_t)(tid + 1)) / (size_t)nth) + 15) & ~size_t(15));

        for (int l = 0; l < N_LAYERS; ++l) {
            const LayerWeights& lw = mdl.layers[l];
            if (m_lo < m_hi) layernorm_480_range(sh.x.data(), sh.ln.data(), m_lo, m_hi, lw.ln1_w.data(), lw.ln1_b.data(), isa);
#ifdef _OPENMP
            #pragma omp barrier
#endif

            team_gemm_in_parallel(sh.ln.data(), M_tot, lw.qkv, sh.qkv.data(), false);

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int idx = 0; idx < tot_sh; ++idx) {
                const int sg = idx / N_HEADS, h = idx % N_HEADS;
                const int t0 = seg_tok_offs[sg], S = seg_tok_offs[sg + 1] - t0;
                flash_rope_one_head(
                    sh.qkv.data() + (size_t)t0 * D_QKV, S, h, mdl.rope_cos.data(), mdl.rope_sin.data(),
                    tl_qh.data(), tl_kh.data(), tl_vh.data(), tl_sc.data(), sh.attn.data() + (size_t)t0 * D_HID, isa
                );
            }

            team_gemm_in_parallel(sh.attn.data(), M_tot, lw.out, sh.x.data(), true);

            if (m_lo < m_hi) layernorm_480_range(sh.x.data(), sh.ln.data(), m_lo, m_hi, lw.ln2_w.data(), lw.ln2_b.data(), isa);
#ifdef _OPENMP
            #pragma omp barrier
#endif

            team_gemm_in_parallel(sh.ln.data(), M_tot, lw.fc1, sh.ffn.data(), false);

            if (ffn_lo < ffn_hi) gelu_range(sh.ffn.data(), ffn_lo, ffn_hi, isa);
#ifdef _OPENMP
            #pragma omp barrier
#endif

            team_gemm_in_parallel(sh.ffn.data(), M_tot, lw.fc2, sh.x.data(), true);
        }
    }

    int r_pos = 0;
    for (int sg = 0; sg < n_segs; ++sg) {
        const int t0 = seg_tok_offs[sg], wl = (seg_tok_offs[sg + 1] - t0) - 2;
        if (wl > 0) {
            std::memcpy(sh.h_int.data() + (size_t)r_pos * D_HID, sh.x.data() + (size_t)(t0 + 1) * D_HID, (size_t)wl * D_HID * sizeof(float));
            r_pos += wl;
        }
    }
    if (r_pos > 0) layernorm_480_range(sh.h_int.data(), sh.h_int.data(), 0, r_pos, mdl.final_ln_w.data(), mdl.final_ln_b.data(), isa);
}

static inline int init_weights(const float* f32_blob, int64_t n_f32, const uint16_t* f16_blob, int64_t n_f16) {
    static constexpr int64_t EXPECT_F32 = 102484, EXPECT_F16 = 33423360;
    if (!f32_blob || !f16_blob || n_f32 != EXPECT_F32 || n_f16 != EXPECT_F16) return -1;

    auto fresh = std::make_shared<ESM35Model>();
    ESM35Model& mdl = *fresh;
    const char* env_bf16 = std::getenv("CLADON_ESM35_BF16");
    const bool pack_bf16 = (detect_isa() == 5) && env_bf16 && env_bf16[0] == '1';
    for (uint32_t u = 0; u < 65536u; ++u) mdl.f16_lut[u] = fp16_to_fp32_scalar((uint16_t)u);

    int64_t p32 = 0, p16 = 0;
    auto take32 = [&](int cnt) { const float* r = f32_blob + p32; p32 += cnt; return r; };
    auto take16 = [&](int cnt) { const uint16_t* r = f16_blob + p16; p16 += cnt; return r; };

    const float* w_emb = take32(N_VOCAB * D_HID);
    mdl.word_emb_scaled.resize(N_VOCAB * D_HID);
    for (int i = 0; i < N_VOCAB * D_HID; ++i) mdl.word_emb_scaled[i] = w_emb[i] * 0.88f;

    const float* inv_freq = take32(12);
    mdl.rope_cos.resize(MAX_SEQ * 12); mdl.rope_sin.resize(MAX_SEQ * 12);
    for (int s = 0; s < MAX_SEQ; ++s)
        for (int k = 0; k < 12; ++k) {
            const float ang = (float)s * inv_freq[k];
            mdl.rope_cos[(size_t)s * 12 + k] = std::cos(ang);
            mdl.rope_sin[(size_t)s * 12 + k] = std::sin(ang);
        }

    for (int l = 0; l < N_LAYERS; ++l) {
        LayerWeights& lw = mdl.layers[l];
        const float* ln1w = take32(D_HID), *ln1b = take32(D_HID), *qkvb = take32(D_QKV), *outb = take32(D_HID);
        const float* ln2w = take32(D_HID), *ln2b = take32(D_HID), *fc1b = take32(D_FFN), *fc2b = take32(D_HID);
        lw.ln1_w.assign(ln1w, ln1w + D_HID); lw.ln1_b.assign(ln1b, ln1b + D_HID);
        lw.ln2_w.assign(ln2w, ln2w + D_HID); lw.ln2_b.assign(ln2b, ln2b + D_HID);
        lw.qkv.pack_from_rowmajor_f16(D_QKV, D_HID, take16(D_QKV * D_HID), qkvb, pack_bf16);
        lw.out.pack_from_rowmajor_f16(D_HID, D_HID, take16(D_HID * D_HID), outb, pack_bf16);
        lw.fc1.pack_from_rowmajor_f16(D_FFN, D_HID, take16(D_FFN * D_HID), fc1b, pack_bf16);
        lw.fc2.pack_from_rowmajor_f16(D_HID, D_FFN, take16(D_HID * D_FFN), fc2b, pack_bf16);
    }

    const float* flnw = take32(D_HID), *flnb = take32(D_HID);
    mdl.final_ln_w.assign(flnw, flnw + D_HID); mdl.final_ln_b.assign(flnb, flnb + D_HID);
    const float* h30b = take32(D_PROJ), *h32w = take32(D_OUT20 * D_PROJ), *h32b = take32(D_OUT20);
    const float* hp0b = take32(D_PROJ), *hp2w = take32(D_OUT20 * D_PROJ), *hp2b = take32(D_OUT20);
    mdl.h3_0.pack_from_rowmajor_f16(D_PROJ, D_HID, take16(D_PROJ * D_HID), h30b, pack_bf16);
    mdl.h3_2_w.assign(h32w, h32w + D_OUT20 * D_PROJ); mdl.h3_2_b.assign(h32b, h32b + D_OUT20);
    mdl.hp_0.pack_from_rowmajor_f16(D_PROJ, D_HID, take16(D_PROJ * D_HID), hp0b, pack_bf16);
    mdl.hp_2_w.assign(hp2w, hp2w + D_OUT20 * D_PROJ); mdl.hp_2_b.assign(hp2b, hp2b + D_OUT20);

    if (p32 != EXPECT_F32 || p16 != EXPECT_F16) return -2;
    mdl.has_bf16_packed = pack_bf16;
    mdl.ready = true;
    {
        std::lock_guard<std::mutex> lk(global_model_mutex());
        global_model_ptr() = std::move(fresh);
    }
    return 0;
}

static inline int encode_batch(
    int N, const int64_t* offsets, const uint8_t* aa_flat,
    float* out_q3, float* out_h_f32, uint16_t* out_h_f16, float* out_qp, int precision_mode
) {
    std::shared_ptr<const ESM35Model> mdl_sp;
    {
        std::lock_guard<std::mutex> lk(global_model_mutex());
        mdl_sp = global_model_ptr();
    }
    if (!mdl_sp || !mdl_sp->ready) return -1;
    const ESM35Model& mdl = *mdl_sp;
    if (N <= 0) return 0;
    if (!offsets) return -2;
    if (offsets[0] < 0) return -3;
    for (int u = 0; u < N; ++u) {
        if (offsets[u + 1] < offsets[u]) return -3;
    }
    if (offsets[N] == 0) return 0;
    if (!aa_flat || !out_q3 || !out_qp || (!out_h_f32 && !out_h_f16)) return -2;

    const int isa = detect_isa();
    const bool allow_bf16 = (precision_mode == 0) && mdl.has_bf16_packed;
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif

    struct PackItem { int first_idx, count, tot_tok, tot_res; };
    vector<int> short_ids, long_ids;
    short_ids.reserve(N);
    int64_t tot_short_tok = 0;
    for (int u = 0; u < N; ++u) {
        const int64_t L = offsets[u + 1] - offsets[u];
        if (L <= 0) continue;
        if (L <= MAX_WIN) { short_ids.push_back(u); tot_short_tok += (L + 2); }
        else long_ids.push_back(u);
    }

    std::sort(short_ids.begin(), short_ids.end(), [&](int a, int b) {
        const int64_t La = offsets[a + 1] - offsets[a], Lb = offsets[b + 1] - offsets[b];
        return (La != Lb) ? (La < Lb) : (a < b);
    });

    // When N is small (e.g. twilight34 N=3..10), pack all short_ids into ONE intra-pack team call
    // so all OpenMP threads parallelize across GEMM 32-col panels & 20 attention heads (100% CPU utilization,
    // AND bit-identical to outer-pack execution because panel/head splits do zero cross-panel reductions!).
    const bool use_intra_team = ((int)short_ids.size() < 2 * n_threads && tot_short_tok <= 4096);
    const int target_pack_tok = use_intra_team ? 4096 : std::clamp((int)(tot_short_tok / std::max<int64_t>(1, 3LL * n_threads)), 96, 384);

    vector<PackItem> packs;
    for (size_t i = 0; i < short_ids.size(); ) {
        int cnt = 0, t_tok = 0, t_res = 0;
        const int first = (int)i;
        while (i < short_ids.size()) {
            const int u = short_ids[i];
            const int L = (int)(offsets[u + 1] - offsets[u]);
            if (cnt > 0 && t_tok + (L + 2) > target_pack_tok) break;
            t_tok += (L + 2); t_res += L; ++cnt; ++i;
        }
        packs.push_back({first, cnt, t_tok, t_res});
    }

    auto fill_pack_tokens = [&](const PackItem& pk, ThreadScratch& sc, vector<int>& seg_offs) {
        sc.ensure(pk.tot_tok, allow_bf16);
        seg_offs.resize(pk.count + 1);
        int cur_t = 0;
        for (int c = 0; c < pk.count; ++c) {
            seg_offs[c] = cur_t;
            const int u = short_ids[pk.first_idx + c];
            const int64_t st = offsets[u];
            const int L = (int)(offsets[u + 1] - st);
            std::memcpy(sc.x.data() + (size_t)cur_t * D_HID, mdl.word_emb_scaled.data(), D_HID * sizeof(float));
            ++cur_t;
            for (int r = 0; r < L; ++r) {
                const uint8_t a = aa_flat[st + r];
                std::memcpy(sc.x.data() + (size_t)cur_t * D_HID, mdl.word_emb_scaled.data() + (size_t)AA_TO_ESM[a < 20 ? a : 20] * D_HID, D_HID * sizeof(float));
                ++cur_t;
            }
            std::memcpy(sc.x.data() + (size_t)cur_t * D_HID, mdl.word_emb_scaled.data() + (size_t)2 * D_HID, D_HID * sizeof(float));
            ++cur_t;
        }
        seg_offs[pk.count] = cur_t;
    };

    auto finish_pack_heads = [&](const PackItem& pk, ThreadScratch& sc) {
        dispatch_gemm_full(sc.h_int.data(), pk.tot_res, mdl.h3_0, sc.proj.data(), false, isa, allow_bf16, sc, mdl.f16_lut.data());
        gelu_range(sc.proj.data(), 0, (size_t)pk.tot_res * D_PROJ, isa);
        int r_cur = 0;
        for (int c = 0; c < pk.count; ++c) {
            const int u = short_ids[pk.first_idx + c];
            const int64_t st = offsets[u];
            const int L = (int)(offsets[u + 1] - st);
            project_head20_softmax(sc.proj.data() + (size_t)r_cur * D_PROJ, L, mdl.h3_2_w.data(), mdl.h3_2_b.data(), out_q3 + (size_t)st * D_OUT20, isa);
            r_cur += L;
        }
        dispatch_gemm_full(sc.h_int.data(), pk.tot_res, mdl.hp_0, sc.proj.data(), false, isa, allow_bf16, sc, mdl.f16_lut.data());
        gelu_range(sc.proj.data(), 0, (size_t)pk.tot_res * D_PROJ, isa);
        r_cur = 0;
        for (int c = 0; c < pk.count; ++c) {
            const int u = short_ids[pk.first_idx + c];
            const int64_t st = offsets[u];
            const int L = (int)(offsets[u + 1] - st);
            project_head20_softmax(sc.proj.data() + (size_t)r_cur * D_PROJ, L, mdl.hp_2_w.data(), mdl.hp_2_b.data(), out_qp + (size_t)st * D_OUT20, isa);
            const float* src_h = sc.h_int.data() + (size_t)r_cur * D_HID;
            if (out_h_f32) std::memcpy(out_h_f32 + (size_t)st * D_HID, src_h, (size_t)L * D_HID * sizeof(float));
            else if (out_h_f16) {
                uint16_t* dst16 = out_h_f16 + (size_t)st * D_HID;
                for (size_t e = 0, ne = (size_t)L * D_HID; e < ne; ++e) dst16[e] = fp32_to_fp16_scalar(src_h[e]);
            }
            r_cur += L;
        }
    };

    if (use_intra_team) {
        static thread_local ThreadScratch sh;
        vector<int> seg_offs;
        for (const PackItem& pk : packs) {
            fill_pack_tokens(pk, sh, seg_offs);
            run_varlen_pack_team(mdl, pk.count, seg_offs.data(), sh, isa, allow_bf16);
            finish_pack_heads(pk, sh);
        }
        sh.maybe_shrink();
    } else {
        const int n_packs = (int)packs.size();
#ifdef _OPENMP
        #pragma omp parallel if (n_packs > 1)
#endif
        {
            static thread_local ThreadScratch sc;
            vector<int> seg_offs;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int p = 0; p < n_packs; ++p) {
                fill_pack_tokens(packs[p], sc, seg_offs);
                run_varlen_pack(mdl, packs[p].count, seg_offs.data(), sc, isa, allow_bf16);
                finish_pack_heads(packs[p], sc);
            }
            sc.maybe_shrink();
        }
    }

    if (!long_ids.empty()) {
        static thread_local ThreadScratch sh;
        vector<float> q3_acc, qp_acc, h_acc, w_acc, q3_win((size_t)MAX_WIN * D_OUT20), qp_win((size_t)MAX_WIN * D_OUT20);
        for (int u : long_ids) {
            const int64_t st = offsets[u];
            const int L = (int)(offsets[u + 1] - st);
            q3_acc.assign((size_t)L * D_OUT20, 0.0f);
            qp_acc.assign((size_t)L * D_OUT20, 0.0f);
            h_acc.assign((size_t)L * D_HID, 0.0f);
            w_acc.assign((size_t)L, 0.0f);

            int pos = 0;
            while (pos < L) {
                const int end = std::min(L, pos + MAX_WIN), wl = end - pos, S = wl + 2;
                sh.ensure(S, allow_bf16);
                int offs2[2] = {0, S};
                std::memcpy(sh.x.data(), mdl.word_emb_scaled.data(), D_HID * sizeof(float));
                for (int r = 0; r < wl; ++r) {
                    const uint8_t a = aa_flat[st + pos + r];
                    std::memcpy(sh.x.data() + (size_t)(1 + r) * D_HID, mdl.word_emb_scaled.data() + (size_t)AA_TO_ESM[a < 20 ? a : 20] * D_HID, D_HID * sizeof(float));
                }
                std::memcpy(sh.x.data() + (size_t)(1 + wl) * D_HID, mdl.word_emb_scaled.data() + (size_t)2 * D_HID, D_HID * sizeof(float));

                run_varlen_pack_team(mdl, 1, offs2, sh, isa, allow_bf16);

                dispatch_gemm_full(sh.h_int.data(), wl, mdl.h3_0, sh.proj.data(), false, isa, allow_bf16, sh, mdl.f16_lut.data());
                gelu_range(sh.proj.data(), 0, (size_t)wl * D_PROJ, isa);
                project_head20_softmax(sh.proj.data(), wl, mdl.h3_2_w.data(), mdl.h3_2_b.data(), q3_win.data(), isa);

                dispatch_gemm_full(sh.h_int.data(), wl, mdl.hp_0, sh.proj.data(), false, isa, allow_bf16, sh, mdl.f16_lut.data());
                gelu_range(sh.proj.data(), 0, (size_t)wl * D_PROJ, isa);
                project_head20_softmax(sh.proj.data(), wl, mdl.hp_2_w.data(), mdl.hp_2_b.data(), qp_win.data(), isa);

                const float denom = std::max(1.0f, (float)(wl - 1));
                for (int r = 0; r < wl; ++r) {
                    const float dl = (pos > 0) ? ((float)r / denom) : 1.0f;
                    const float dr = (end < L) ? ((float)(wl - 1 - r) / denom) : 1.0f;
                    const float wt = std::min(1.0f, std::max(0.1f, 2.0f * std::min(dl, dr)));
                    w_acc[pos + r] += wt;
                    for (int c = 0; c < D_OUT20; ++c) {
                        q3_acc[(size_t)(pos + r) * D_OUT20 + c] += wt * q3_win[(size_t)r * D_OUT20 + c];
                        qp_acc[(size_t)(pos + r) * D_OUT20 + c] += wt * qp_win[(size_t)r * D_OUT20 + c];
                    }
                    float* hd = h_acc.data() + (size_t)(pos + r) * D_HID;
                    const float* hs = sh.h_int.data() + (size_t)r * D_HID;
                    for (int d = 0; d < D_HID; ++d) hd[d] += wt * hs[d];
                }
                if (end == L) break;
                pos += WIN_STRIDE;
            }
            for (int r = 0; r < L; ++r) {
                const float inv_w = 1.0f / std::max(w_acc[r], 1e-6f);
                for (int c = 0; c < D_OUT20; ++c) {
                    out_q3[(size_t)(st + r) * D_OUT20 + c] = q3_acc[(size_t)r * D_OUT20 + c] * inv_w;
                    out_qp[(size_t)(st + r) * D_OUT20 + c] = qp_acc[(size_t)r * D_OUT20 + c] * inv_w;
                }
                if (out_h_f32) {
                    float* hd = out_h_f32 + (size_t)(st + r) * D_HID;
                    const float* hs = h_acc.data() + (size_t)r * D_HID;
                    for (int d = 0; d < D_HID; ++d) hd[d] = hs[d] * inv_w;
                } else if (out_h_f16) {
                    uint16_t* hd16 = out_h_f16 + (size_t)(st + r) * D_HID;
                    const float* hs = h_acc.data() + (size_t)r * D_HID;
                    for (int d = 0; d < D_HID; ++d) hd16[d] = fp32_to_fp16_scalar(hs[d] * inv_w);
                }
            }
        }
        sh.maybe_shrink();
    }
    return 0;
}

} // namespace esm35_cpu
} // namespace cladon

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
