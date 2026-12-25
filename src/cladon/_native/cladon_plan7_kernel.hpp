#pragma once
#include <functional>
#include "cladon_msa_core.hpp"

namespace cladon {
namespace plan7 {

static float solve_ka_beta_vec(const std::vector<double>& s) {
    if (s.size() < 16) return 1.0f;
    double mx = -1e30;
    for (double v : s) if (v > mx) mx = v;
    const double invn = 1.0 / (double)s.size();
    auto cgf = [&](double b) {
        double sh = b * mx, acc = 0.0;
        for (double v : s) acc += std::exp(b * v - sh);
        return std::log(std::max(acc * invn, 1e-300)) + sh;
    };
    if (cgf(0.15) >= 0.0) return 0.15f;
    if (cgf(4.50) <= 0.0) return 4.50f;
    double lo = 0.15, hi = 4.50;
    for (int it = 0; it < 30; ++it) {
        double mid = 0.5 * (lo + hi);
        if (cgf(mid) < 0.0) lo = mid; else hi = mid;
        if (hi - lo < 1e-4) break;
    }
    return (float)(0.5 * (lo + hi));
}

// ---------------------------------------------------------------------------
// Part 1: Unit-Std Subfamily Kernel Plan-7 Profile-HMM Projection (O(sum L))
// ---------------------------------------------------------------------------
struct HMMProf {
    int M_m = 0, A = 0, D = 0;
    std::vector<float> S_aa, M3, Z_emb, P_ps;
    std::vector<float> ld1_i, ld2_i, ld1_d, ld2_d, lmm;
};

static HMMProf build_clade_profile(
    int K_core, int M_B, const int* core_ids, const int* core_pos,
    const std::vector<int>& mcols, const std::vector<double>& bw,
    const int64_t* off, const uint8_t* aa, const float* q3,
    const float* z32, const uint16_t* z16, const float* qp,
    int A, int D, const float* pi_seq, const float* M_seq, const float* M_3di,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    float d1, float d2
) {
    HMMProf H;
    const int M_m = (int)mcols.size();
    H.M_m = M_m; H.A = A; H.D = D;
    const bool use_3di = (q3 != nullptr && M_3di != nullptr && w_3di > 0.0f);
    const bool use_emb = ((z32 != nullptr || z16 != nullptr) && D > 0 && w_emb > 0.0f);
    const bool use_pssm = (qp != nullptr && w_pssm > 0.0f && A == 20);
    H.S_aa.assign((size_t)M_m * A, 0.0f);
    if (use_3di) H.M3.assign((size_t)M_m * 20, 0.0f);
    if (use_emb) H.Z_emb.assign((size_t)M_m * D, 0.0f);
    if (use_pssm) H.P_ps.assign((size_t)M_m * 20, 0.0f);

    double pi3_u[20];
    for (int s = 0; s < 20; ++s) pi3_u[s] = 0.05;

    double sum_bw = 0.0;
    for (double x : bw) sum_bw += x;
    const double inv_K = 1.0 / (double)std::max(1, K_core);
    std::vector<float> ztmp(use_emb ? D : 0, 0.0f);

    for (int m = 0; m < M_m; ++m) {
        int c = mcols[m];
        double p_aa[32] = {0.0}, p_3d[20] = {0.0}, p_ps[20] = {0.0};
        double w_aa = 0.0, w_3 = 0.0, w_p = 0.0, wsum = 0.0;
        std::vector<double> zacc(use_emb ? D : 0, 0.0);
        for (int pass = 0; pass < 2; ++pass) {
            w_aa = w_3 = w_p = wsum = 0.0;
            for (int a = 0; a < A; ++a) p_aa[a] = 0.0;
            for (int s = 0; s < 20; ++s) { p_3d[s] = 0.0; p_ps[s] = 0.0; }
            std::fill(zacc.begin(), zacc.end(), 0.0);
            for (int k = 0; k < K_core; ++k) {
                int r = core_pos[(size_t)k * M_B + c];
                double wk = (pass == 0) ? bw[k] : inv_K;
                if (r < 0 || wk <= 0.0) continue;
                int u = core_ids[k];
                int64_t gi = off[u] + r;
                wsum += wk;
                uint8_t a = aa[gi];
                if (a < A) { p_aa[a] += wk; w_aa += wk; }
                if (use_3di) {
                    const float* q = q3 + (size_t)gi * 20;
                    for (int s = 0; s < 20; ++s) p_3d[s] += wk * (double)q[s];
                    w_3 += wk;
                }
                if (use_pssm) {
                    const float* q = qp + (size_t)gi * 20;
                    for (int s = 0; s < 20; ++s) p_ps[s] += wk * (double)q[s];
                    w_p += wk;
                }
                if (use_emb) {
                    double n2 = 0.0;
                    if (z32) {
                        const float* zv = z32 + (size_t)gi * D;
                        for (int d = 0; d < D; ++d) n2 += (double)zv[d] * zv[d];
                        double inr = (n2 > 1e-12) ? (wk / std::sqrt(n2)) : 0.0;
                        for (int d = 0; d < D; ++d) zacc[d] += inr * (double)zv[d];
                    } else {
                        const uint16_t* zv = z16 + (size_t)gi * D;
                        for (int d = 0; d < D; ++d) { ztmp[d] = msa_fp16_to_fp32(zv[d]); n2 += (double)ztmp[d] * ztmp[d]; }
                        double inr = (n2 > 1e-12) ? (wk / std::sqrt(n2)) : 0.0;
                        for (int d = 0; d < D; ++d) zacc[d] += inr * (double)ztmp[d];
                    }
                }
            }
            if (wsum > 1e-4 * std::max(1e-12, sum_bw)) break;
        }
        double inv_aa = (w_aa > 1e-12) ? (1.0 / (w_aa + 0.01)) : 0.0;
        for (int a = 0; a < A; ++a) {
            p_aa[a] = (w_aa > 1e-12) ? ((p_aa[a] + 0.01 * (double)pi_seq[a]) * inv_aa) : (double)pi_seq[a];
        }
        float* saa = H.S_aa.data() + (size_t)m * A;
        for (int b = 0; b < A; ++b) {
            double acc = 0.0;
            for (int a = 0; a < A; ++a) acc += p_aa[a] * (double)M_seq[(size_t)a * A + b];
            saa[b] = w_seq * (float)std::log(std::max(acc, 1e-6));
        }
        if (use_3di) {
            double inv_3 = (w_3 > 1e-12) ? (1.0 / w_3) : 0.0;
            for (int s = 0; s < 20; ++s) p_3d[s] = (w_3 > 1e-12) ? (p_3d[s] * inv_3) : pi3_u[s];
            float* m3p = H.M3.data() + (size_t)m * 20;
            for (int b = 0; b < 20; ++b) {
                double acc = 0.0;
                for (int a = 0; a < 20; ++a) acc += p_3d[a] * (double)M_3di[(size_t)a * 20 + b];
                m3p[b] = (float)acc;
            }
        }
        if (use_pssm) {
            double inv_p = (w_p > 1e-12) ? (1.0 / w_p) : 0.0;
            float* pp = H.P_ps.data() + (size_t)m * 20;
            for (int s = 0; s < 20; ++s) {
                double ps_v = (w_p > 1e-12) ? (p_ps[s] * inv_p) : (double)pi_seq[s];
                pp[s] = (float)(ps_v / std::max((double)pi_seq[s], 1e-6));
            }
        }
        if (use_emb) {
            double n2 = 0.0;
            for (int d = 0; d < D; ++d) n2 += zacc[d] * zacc[d];
            double invn = (n2 > 1e-12) ? (1.0 / std::sqrt(n2)) : 0.0;
            float* zp = H.Z_emb.data() + (size_t)m * D;
            for (int d = 0; d < D; ++d) zp[d] = (float)(zacc[d] * invn);
        }
    }

    // Position-specific bi-affine transition log-probabilities (empirical-Bayes Dirichlet prior 1/sqrt(K_eff))
    H.ld1_i.resize(M_m + 1); H.ld2_i.resize(M_m + 1);
    H.ld1_d.resize(M_m);     H.ld2_d.resize(M_m);
    H.lmm.resize(M_m + 1);
    std::vector<double> w_ins(M_m + 1, 0.0), w_del(M_m, 0.0);
    double w2 = 0.0;
    for (int k = 0; k < K_core; ++k) {
        double wk = bw[k];
        w2 += wk * wk;
        int prev_r = -1;
        int u = core_ids[k];
        int Lu = (int)(off[u + 1] - off[u]);
        for (int m = 0; m < M_m; ++m) {
            int r = core_pos[(size_t)k * M_B + mcols[m]];
            if (r < 0) w_del[m] += wk;
            else {
                if (prev_r >= 0 && r > prev_r + 1) w_ins[m] += wk;
                else if (prev_r < 0 && r > 0) w_ins[0] += wk;
                prev_r = r;
            }
        }
        if (prev_r >= 0 && prev_r + 1 < Lu) w_ins[M_m] += wk;
    }
    const double keff = (w2 > 1e-12) ? (1.0 / w2) : (double)std::max(1, K_core);
    const double alpha0 = 1.0 / std::sqrt(std::max(1.0, keff));
    for (int m = 0; m <= M_m; ++m) {
        double pi1 = std::clamp((w_ins[m] + alpha0 * d1) / (1.0 + alpha0), 1e-5, 0.45);
        double pi2 = std::clamp(pi1 * (d2 / std::max(d1, 1e-5f)), 1e-6, 0.20);
        H.ld1_i[m] = (float)std::log(pi1);
        H.ld2_i[m] = (float)std::log(pi2);
        double pd1 = (m < M_m) ? std::clamp((w_del[m] + alpha0 * d1) / (1.0 + alpha0), 1e-5, 0.45) : (double)d1;
        double pd2 = std::clamp(pd1 * (d2 / std::max(d1, 1e-5f)), 1e-6, 0.20);
        if (m < M_m) {
            H.ld1_d[m] = (float)std::log(pd1);
            H.ld2_d[m] = (float)std::log(pd2);
        }
        H.lmm[m] = (float)std::log(std::max(0.05, 1.0 - (pi1 + pi2 + pd1 + pd2)));
    }
    return H;
}

static int kernel_plan7_project_impl(
    int N, const int64_t* off, const uint8_t* aa, const float* q3,
    const float* z32, const uint16_t* z16, const float* qp,
    int A, int D, const float* pi_seq, const float* M_seq, const float* M_3di,
    int K_core, int M_B, const int* core_ids, const int* core_pos, const float* core_gam,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    float em_d1, float em_e1, float em_d2, float em_e2,
    float match_occ_min,
    int n_groups, const int* seq_group, const float* group_core_w,
    int* out_col, int* out_M_m, int* out_match_cols, float* out_match_gamma
) {
    if (N <= 0 || K_core <= 0 || M_B <= 0) {
        if (out_M_m) *out_M_m = 0;
        int M0 = 0;
        for (int u = 0; u < N; ++u) {
            int L = (int)(off[u + 1] - off[u]);
            for (int r = 0; r < L; ++r) out_col[off[u] + r] = r;
            M0 = std::max(M0, L);
        }
        return M0;
    }

    // Step 1: Henikoff sequence weights across K_core backbone
    std::vector<double> c_w(K_core, 1.0 / (double)K_core);
    {
        std::vector<double> w_acc(K_core, 0.0);
        int active_cols = 0;
        for (int c = 0; c < M_B; ++c) {
            int cnt[32] = {0}, n_syms = 0, n_pres = 0;
            for (int k = 0; k < K_core; ++k) {
                int r = core_pos[(size_t)k * M_B + c];
                if (r >= 0) {
                    uint8_t a = aa[off[core_ids[k]] + r];
                    if (a < A) { if (cnt[a] == 0) ++n_syms; ++cnt[a]; ++n_pres; }
                }
            }
            if (n_syms >= 2 && n_pres >= 2) {
                ++active_cols;
                for (int k = 0; k < K_core; ++k) {
                    int r = core_pos[(size_t)k * M_B + c];
                    if (r >= 0) {
                        uint8_t a = aa[off[core_ids[k]] + r];
                        if (a < A && cnt[a] > 0) w_acc[k] += 1.0 / ((double)n_syms * (double)cnt[a]);
                    }
                }
            }
        }
        double sw = 0.0;
        for (double v : w_acc) sw += v;
        if (active_cols > 0 && sw > 1e-12) {
            for (int k = 0; k < K_core; ++k) c_w[k] = w_acc[k] / sw;
        }
    }

    // Step 2: Canonical Plan-7 Match-state selection (occ >= match_occ_min, posterior agreement gamma >= 0.05)
    std::vector<int> mcols;
    mcols.reserve(M_B);
    for (int c = 0; c < M_B; ++c) {
        double occ = 0.0;
        for (int k = 0; k < K_core; ++k) {
            if (core_pos[(size_t)k * M_B + c] >= 0) occ += c_w[k];
        }
        double gam = core_gam ? std::clamp((double)core_gam[c], 0.0, 1.0) : 1.0;
        if ((float)occ >= match_occ_min && gam >= 0.05) mcols.push_back(c);
    }
    const int M_m = (int)mcols.size();
    if (out_M_m) *out_M_m = M_m;

    if (M_m == 0) {
        int M0 = 0;
        for (int u = 0; u < N; ++u) {
            int L = (int)(off[u + 1] - off[u]);
            for (int r = 0; r < L; ++r) out_col[off[u] + r] = r;
            M0 = std::max(M0, L);
        }
        return M0;
    }

    const float d1 = std::clamp(em_d1, 1e-5f, 0.24f);
    const float d2 = std::clamp(em_d2, 1e-6f, 0.12f);
    const float e1 = std::clamp(em_e1, 0.02f, 0.985f);
    const float e2 = std::clamp(em_e2, 0.50f, 0.995f);

    // Step 3: Build G clade-weighted Plan-7 HMM profiles sharing exact match indices 0..M_m-1
    const int nG = (n_groups > 1 && seq_group && group_core_w) ? n_groups : 1;
    std::vector<HMMProf> profs(nG);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < nG; ++g) {
        std::vector<double> bw(K_core, 0.0);
        if (nG > 1) {
            double sw = 0.0;
            for (int k = 0; k < K_core; ++k) {
                bw[k] = c_w[k] * std::max(0.0, (double)group_core_w[(size_t)g * K_core + k]);
                sw += bw[k];
            }
            if (sw > 1e-12) for (double& x : bw) x /= sw;
            else bw = c_w;
        } else {
            bw = c_w;
        }
        profs[g] = build_clade_profile(
            K_core, M_B, core_ids, core_pos, mcols, bw,
            off, aa, q3, z32, z16, qp, A, D, pi_seq, M_seq, M_3di,
            w_seq, w_3di, w_emb, w_pssm, d1, d2
        );
    }

    // Step 4: Parallel O(N * L * M_m) bi-affine Plan-7 Viterbi projection
    const bool use_3di = (q3 != nullptr && M_3di != nullptr && w_3di > 0.0f);
    const bool use_emb = ((z32 != nullptr || z16 != nullptr) && D > 0 && w_emb > 0.0f);
    const bool use_pssm = (qp != nullptr && w_pssm > 0.0f && A == 20);
    const float le1 = std::log(e1), l1me1 = std::log(std::max(1e-5f, 1.0f - e1));
    const float le2 = std::log(e2), l1me2 = std::log(std::max(1e-5f, 1.0f - e2));
    float inv_pi[32];
    for (int a = 0; a < A; ++a) inv_pi[a] = 1.0f / std::max(pi_seq[a], 1e-6f);

    // Flat per-residue tag: < 0 encodes matched state -(m + 1); >= 0 encodes insert bucket k in [0..M_m].
    // Eliminates N * (M_m + 1) nested std::vector allocations and cuts Viterbi traceback RAM 5x via bit-packing.
    std::vector<int32_t> res_tag((size_t)off[N], 0);
    std::vector<int> bkt_w(M_m + 1, 0);

    #pragma omp parallel
    {
        std::vector<float> S, zu, E, rmu, rinv, cmu, cinv;
        std::vector<double> csum, csq, bg;
        std::vector<uint8_t> tb;
        std::vector<float> pM, pI1, pD1, pI2, pD2, cM, cI1, cD1, cI2, cD2;
        std::vector<int> loc_bkt_w(M_m + 1, 0), cnt_u(M_m + 1, 0);

        #pragma omp for schedule(dynamic, 4) nowait
        for (int u = 0; u < N; ++u) {
            const int Lu = (int)(off[u + 1] - off[u]);
            if (Lu <= 0) continue;

            const int gid = (nG > 1) ? std::clamp(seq_group[u], 0, nG - 1) : 0;
            const HMMProf& H = profs[gid];
            const int64_t su = off[u];

            {
                const size_t cells = (size_t)M_m * (size_t)Lu;
                S.assign(cells, 0.0f);
                if (use_emb) {
                    zu.resize((size_t)Lu * D);
                    for (int r = 0; r < Lu; ++r) {
                        float* dst = zu.data() + (size_t)r * D;
                        double n2 = 0.0;
                        if (z32) {
                            const float* src = z32 + (size_t)(su + r) * D;
                            for (int d = 0; d < D; ++d) { dst[d] = src[d]; n2 += (double)src[d] * src[d]; }
                        } else {
                            const uint16_t* src = z16 + (size_t)(su + r) * D;
                            for (int d = 0; d < D; ++d) { float v = msa_fp16_to_fp32(src[d]); dst[d] = v; n2 += (double)v * v; }
                        }
                        float inv = (n2 > 1e-16) ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
                        for (int d = 0; d < D; ++d) dst[d] *= inv;
                    }
                    E.resize(cells);
                    msa_gemm_nt(H.Z_emb.data(), zu.data(), E.data(), M_m, Lu, D);
                    (void)rmu; (void)rinv; (void)cmu; (void)cinv; (void)csum; (void)csq;
                    const float we_p = w_emb * sym_jacobi_sinkhorn1_eba(E.data(), M_m, Lu);
                    #pragma omp simd
                    for (size_t k = 0; k < cells; ++k) S[k] = we_p * (E[k] - 0.5f);
                }
                (void)inv_pi;
                for (int m = 0; m < M_m; ++m) {
                    float* srow = S.data() + (size_t)m * Lu;
                    const float* saa = H.S_aa.data() + (size_t)m * A;
                    for (int r = 0; r < Lu; ++r) {
                        uint8_t a = aa[su + r];
                        if (a < A) srow[r] += saa[a];
                    }
                }
                if (use_3di) {
                    E.resize(cells);
                    msa_gemm_nt(H.M3.data(), q3 + (size_t)su * 20, E.data(), M_m, Lu, 20);
                    #pragma omp simd
                    for (size_t k = 0; k < cells; ++k) S[k] += w_3di * std::log(std::max(E[k], 1e-6f));
                }
                if (use_pssm) {
                    E.resize(cells);
                    msa_gemm_nt(H.P_ps.data(), qp + (size_t)su * 20, E.data(), M_m, Lu, 20);
                    #pragma omp simd
                    for (size_t k = 0; k < cells; ++k) S[k] += w_pssm * std::log(std::max(E[k], 1e-6f));
                }
                {
                    const int sm = std::max(1, M_m / 48), sr = std::max(1, Lu / 48);
                    bg.clear();
                    for (int m = 0; m < M_m; m += sm) {
                        double fm = (double)m / (double)M_m;
                        const float* row = S.data() + (size_t)m * Lu;
                        for (int r = 0; r < Lu; r += sr) {
                            if (M_m > 20 && Lu > 20 && std::fabs(fm - (double)r / (double)Lu) < 0.08) continue;
                            bg.push_back((double)row[r]);
                        }
                    }
                    float bka = solve_ka_beta_vec(bg);
                    for (float& v : S) v *= bka;
                }

                // 1-byte bit-packed 5-state bi-affine Plan-7 Viterbi (bits 0..2: tbM, bit 3: tbI1, bit 4: tbI2, bit 5: tbD1, bit 6: tbD2)
                static constexpr float NINF = -1e28f;
                tb.resize(cells);
                pM.assign(Lu + 1, NINF); pI1.assign(Lu + 1, NINF); pD1.assign(Lu + 1, NINF); pI2.assign(Lu + 1, NINF); pD2.assign(Lu + 1, NINF);
                cM.resize(Lu + 1); cI1.resize(Lu + 1); cD1.resize(Lu + 1); cI2.resize(Lu + 1); cD2.resize(Lu + 1);
                pM[0] = 0.0f;
                for (int j = 1; j <= Lu; ++j) {
                    pD1[j] = H.ld1_i[0] + le1 * (j - 1);
                    pD2[j] = H.ld2_i[0] + le2 * (j - 1);
                }
                for (int i = 1; i <= M_m; ++i) {
                    const float lmm_i = H.lmm[i - 1];
                    const float ldel1 = H.ld1_d[i - 1], ldel2 = H.ld2_d[i - 1];
                    const float lins1 = H.ld1_i[i],     lins2 = H.ld2_i[i];
                    cM[0] = NINF;
                    cI1[0] = (i == 1) ? ldel1 : (pI1[0] + le1);
                    cI2[0] = (i == 1) ? ldel2 : (pI2[0] + le2);
                    cD1[0] = cD2[0] = NINF;
                    const float* srow = S.data() + (size_t)(i - 1) * Lu;
                    uint8_t* trow = tb.data() + (size_t)(i - 1) * Lu;
                    for (int j = 1; j <= Lu; ++j) {
                        float v0 = pM[j - 1] + lmm_i; uint8_t code = 0;
                        float v1 = pI1[j - 1] + l1me1; if (v1 > v0) { v0 = v1; code = 1; }
                        float v2 = pD1[j - 1] + l1me1; if (v2 > v0) { v0 = v2; code = 2; }
                        float v3 = pI2[j - 1] + l1me2; if (v3 > v0) { v0 = v3; code = 3; }
                        float v4 = pD2[j - 1] + l1me2; if (v4 > v0) { v0 = v4; code = 4; }
                        cM[j] = v0 + srow[j - 1];

                        float im1 = pM[j] + ldel1, ii1 = pI1[j] + le1;
                        if (im1 >= ii1) cI1[j] = im1; else { cI1[j] = ii1; code |= 8u; }
                        float im2 = pM[j] + ldel2, ii2 = pI2[j] + le2;
                        if (im2 >= ii2) cI2[j] = im2; else { cI2[j] = ii2; code |= 16u; }

                        float dm1 = cM[j - 1] + lins1, dd1 = cD1[j - 1] + le1;
                        if (dm1 >= dd1) cD1[j] = dm1; else { cD1[j] = dd1; code |= 32u; }
                        float dm2 = cM[j - 1] + lins2, dd2 = cD2[j - 1] + le2;
                        if (dm2 >= dd2) cD2[j] = dm2; else { cD2[j] = dd2; code |= 64u; }
                        trow[j - 1] = code;
                    }
                    std::swap(pM, cM); std::swap(pI1, cI1); std::swap(pD1, cD1); std::swap(pI2, cI2); std::swap(pD2, cD2);
                }
                int ci = M_m, cj = Lu;
                float best_end = pM[Lu]; int st = 0;
                if (pI1[Lu] > best_end) { best_end = pI1[Lu]; st = 1; }
                if (pD1[Lu] > best_end) { best_end = pD1[Lu]; st = 2; }
                if (pI2[Lu] > best_end) { best_end = pI2[Lu]; st = 3; }
                if (pD2[Lu] > best_end) { best_end = pD2[Lu]; st = 4; }
                while (ci > 0 && cj > 0) {
                    const uint8_t code = tb[(size_t)(ci - 1) * Lu + (size_t)(cj - 1)];
                    if (st == 0) {
                        res_tag[su + cj - 1] = -ci;
                        st = (int)(code & 7u); --ci; --cj;
                    } else if (st == 1) {
                        st = (code & 8u) ? 1 : 0; --ci;
                    } else if (st == 2) {
                        res_tag[su + cj - 1] = ci;
                        st = (code & 32u) ? 2 : 0; --cj;
                    } else if (st == 3) {
                        st = (code & 16u) ? 3 : 0; --ci;
                    } else {
                        res_tag[su + cj - 1] = ci;
                        st = (code & 64u) ? 4 : 0; --cj;
                    }
                }
                while (cj > 0) { res_tag[su + cj - 1] = 0; --cj; }
            }

            std::fill(cnt_u.begin(), cnt_u.end(), 0);
            for (int r = 0; r < Lu; ++r) {
                int32_t tg = res_tag[su + r];
                if (tg >= 0) {
                    int w = ++cnt_u[tg];
                    if (w > loc_bkt_w[tg]) loc_bkt_w[tg] = w;
                }
            }
        }
        #pragma omp critical
        for (int k = 0; k <= M_m; ++k) if (loc_bkt_w[k] > bkt_w[k]) bkt_w[k] = loc_bkt_w[k];
    }

    // Step 5: Assemble sparse O(sum L) residue->column indices from flat res_tag
    std::vector<int> bkt_off(M_m + 1, 0), m_col_pos(M_m, 0);
    int cur = 0;
    for (int m = 0; m < M_m; ++m) {
        bkt_off[m] = cur;
        cur += bkt_w[m];
        m_col_pos[m] = cur;
        ++cur;
    }
    bkt_off[M_m] = cur;
    cur += bkt_w[M_m];
    const int M_out = cur;

    if (out_match_cols) {
        for (int m = 0; m < M_m; ++m) out_match_cols[m] = m_col_pos[m];
    }
    if (out_match_gamma) {
        for (int m = 0; m < M_m; ++m) out_match_gamma[m] = core_gam ? core_gam[mcols[m]] : 1.0f;
    }

    #pragma omp parallel for schedule(static)
    for (int u = 0; u < N; ++u) {
        const int64_t su = off[u];
        const int Lu = (int)(off[u + 1] - su);
        if (Lu <= 0) continue;
        int n_b0 = 0;
        for (int r = 0; r < Lu; ++r) {
            if (res_tag[su + r] == 0) ++n_b0;
            else break;
        }
        int cur_bkt = -1, bkt_pos = 0;
        for (int r = 0; r < Lu; ++r) {
            int32_t tg = res_tag[su + r];
            if (tg < 0) {
                out_col[su + r] = m_col_pos[(-tg) - 1];
                cur_bkt = -1;
            } else {
                if (tg != cur_bkt) {
                    cur_bkt = tg;
                    bkt_pos = (tg == 0) ? (bkt_off[0] + bkt_w[0] - n_b0) : bkt_off[tg];
                }
                out_col[su + r] = bkt_pos++;
            }
        }
    }
    return M_out;
}

// ---------------------------------------------------------------------------
// Part 2: Karlin-Altschul Homology-Factored Progressive Insert Packing
// ---------------------------------------------------------------------------
struct Profile {
    int M = 0, A = 0, D = 0;
    double W = 0.0;
    std::vector<float> occ, act, act_bet, res_cont;
    std::vector<float> w_start, w_end;
    std::vector<float> paa, p3d, pps, emb;

    void compute_act() {
        act.resize(M);
        act_bet.resize(M + 1);
        res_cont.resize(M + 1);
        double run = 0.0;
        const double invW = W > 1e-12 ? (1.0 / W) : 0.0;
        act_bet[0] = 0.0f;
        res_cont[0] = 0.0f;
        for (int c = 0; c < M; ++c) {
            run += w_start[c];
            act[c] = (float)std::max((double)occ[c], std::min(1.0, run * invW));
            double rc = std::max(0.0, (double)occ[c] - (double)w_end[c] * invW);
            run = std::max(0.0, run - w_end[c]);
            act_bet[c + 1] = (float)std::min(1.0, run * invW);
            res_cont[c + 1] = (float)std::min((double)act_bet[c + 1], rc);
        }
        act_bet[M] = 0.0f;
        res_cont[M] = 0.0f;
    }
};

struct AlignMap {
    std::vector<int> a2o, b2o;
    int M = 0;
};

static AlignMap mate_to_map(const std::vector<int>& mate, int m1, int m2) {
    AlignMap r;
    r.a2o.assign(m1, -1);
    r.b2o.assign(m2, -1);
    int j = 0, o = 0;
    for (int i = 0; i < m1; ++i) {
        if (mate[i] >= 0) {
            while (j < mate[i]) r.b2o[j++] = o++;
            r.b2o[j++] = o;
            r.a2o[i] = o++;
        } else {
            r.a2o[i] = o++;
        }
    }
    while (j < m2) r.b2o[j++] = o++;
    r.M = o;
    return r;
}

static uint64_t fnv1a_seq(const uint8_t* aa, int L) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < L; ++i) {
        h ^= (uint64_t)aa[i];
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)L;
    h *= 1099511628211ULL;
    return h;
}

static Profile make_leaf_profile(
    int L, int A, int D,
    const uint8_t* aa, const float* q3, const float* z32, const uint16_t* z16, const float* qp,
    const float* pi_seq
) {
    Profile P;
    P.M = L; P.A = A; P.D = D; P.W = 1.0;
    P.occ.assign(L, 1.0f);
    P.w_start.assign(L, 0.0f);
    P.w_end.assign(L, 0.0f);
    if (L > 0) { P.w_start[0] = 1.0f; P.w_end[L - 1] = 1.0f; }
    P.compute_act();
    P.paa.assign((size_t)L * A, 0.0f);
    for (int i = 0; i < L; ++i) {
        if (aa[i] < A) P.paa[(size_t)i * A + aa[i]] = 1.0f;
        else for (int a = 0; a < A; ++a) P.paa[(size_t)i * A + a] = pi_seq[a];
    }
    if (q3) P.p3d.assign(q3, q3 + (size_t)L * 20);
    if (qp) P.pps.assign(qp, qp + (size_t)L * 20);
    if (D > 0 && (z32 || z16)) {
        P.emb.resize((size_t)L * D);
        for (int i = 0; i < L; ++i) {
            float* dst = P.emb.data() + (size_t)i * D;
            double n2 = 0.0;
            if (z32) {
                const float* src = z32 + (size_t)i * D;
                for (int d = 0; d < D; ++d) { dst[d] = src[d]; n2 += (double)src[d] * src[d]; }
            } else {
                const uint16_t* src = z16 + (size_t)i * D;
                for (int d = 0; d < D; ++d) { float v = msa_fp16_to_fp32(src[d]); dst[d] = v; n2 += (double)v * v; }
            }
            float inv = n2 > 1e-12 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
            for (int d = 0; d < D; ++d) dst[d] *= inv;
        }
    }
    return P;
}

static void score_profiles(
    const Profile& PA, const Profile& PB,
    const float* M_seq, const float* M_3di, const float* inv_pi,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    std::vector<float>& S_out
) {
    const int M1 = PA.M, M2 = PB.M, A = PA.A, D = PA.D;
    S_out.assign((size_t)M1 * M2, 0.0f);
    if (M1 == 0 || M2 == 0) return;

    if (w_emb > 0.0f && D > 0 && !PA.emb.empty() && !PB.emb.empty()) {
        std::vector<float> E((size_t)M1 * M2);
        msa_gemm_nt(PA.emb.data(), PB.emb.data(), E.data(), M1, M2, D);
        std::vector<double> wa(M1), wb(M2);
        for (int i = 0; i < M1; ++i) wa[i] = std::max(1e-4, (double)PA.occ[i]);
        for (int j = 0; j < M2; ++j) wb[j] = std::max(1e-4, (double)PB.occ[j]);
        const float we_s = w_emb * sym_jacobi_sinkhorn1_eba(E.data(), M1, M2, wa.data(), wb.data());
        #pragma omp simd
        for (size_t k = 0; k < (size_t)M1 * M2; ++k) S_out[k] = we_s * (E[k] - 0.5f);
    }

    if (w_seq > 0.0f && M_seq) {
        std::vector<float> U((size_t)M1 * A);
        for (int i = 0; i < M1; ++i) {
            const float* pa = PA.paa.data() + (size_t)i * A;
            float* ui = U.data() + (size_t)i * A;
            for (int b = 0; b < A; ++b) {
                float acc = 0.0f;
                for (int a = 0; a < A; ++a) acc += pa[a] * M_seq[(size_t)a * A + b];
                ui[b] = acc;
            }
        }
        std::vector<float> T((size_t)M1 * M2);
        msa_gemm_nt(U.data(), PB.paa.data(), T.data(), M1, M2, A);
        #pragma omp simd
        for (size_t k = 0; k < T.size(); ++k) S_out[k] += w_seq * std::log(std::max(T[k], 1e-12f));
    }

    if (w_3di > 0.0f && M_3di && !PA.p3d.empty() && !PB.p3d.empty()) {
        std::vector<float> U((size_t)M1 * 20);
        for (int i = 0; i < M1; ++i) {
            const float* pa = PA.p3d.data() + (size_t)i * 20;
            float* ui = U.data() + (size_t)i * 20;
            for (int b = 0; b < 20; ++b) {
                float acc = 0.0f;
                for (int a = 0; a < 20; ++a) acc += pa[a] * M_3di[(size_t)a * 20 + b];
                ui[b] = acc;
            }
        }
        std::vector<float> T((size_t)M1 * M2);
        msa_gemm_nt(U.data(), PB.p3d.data(), T.data(), M1, M2, 20);
        #pragma omp simd
        for (size_t k = 0; k < T.size(); ++k) S_out[k] += w_3di * std::log(std::max(T[k], 1e-12f));
    }

    if (w_pssm > 0.0f && A == 20 && !PA.pps.empty() && !PB.pps.empty()) {
        std::vector<float> U((size_t)M1 * 20);
        for (int i = 0; i < M1; ++i) {
            const float* pa = PA.pps.data() + (size_t)i * 20;
            float* ui = U.data() + (size_t)i * 20;
            for (int a = 0; a < 20; ++a) ui[a] = pa[a] * inv_pi[a];
        }
        std::vector<float> T((size_t)M1 * M2);
        msa_gemm_nt(U.data(), PB.pps.data(), T.data(), M1, M2, 20);
        #pragma omp simd
        for (size_t k = 0; k < T.size(); ++k) S_out[k] += w_pssm * std::log(std::max(T[k], 1e-12f));
    }

    // Weighted off-diagonal Karlin-Altschul beta calibration
    std::vector<double> ca(M1), cb(M2);
    double sa = 0.0, sb = 0.0;
    for (int i = 0; i < M1; ++i) { sa += std::max(1e-4, (double)PA.occ[i]); ca[i] = sa; }
    for (int j = 0; j < M2; ++j) { sb += std::max(1e-4, (double)PB.occ[j]); cb[j] = sb; }
    for (int i = 0; i < M1; ++i) ca[i] /= sa;
    for (int j = 0; j < M2; ++j) cb[j] /= sb;

    int step1 = std::max(1, M1 / 64), step2 = std::max(1, M2 / 64);
    double mx = -1e30;
    struct Samp { double s, w; };
    std::vector<Samp> samp;
    samp.reserve(4096);
    for (int i = 0; i < M1; i += step1) {
        double wi = std::max(1e-4, (double)PA.occ[i]);
        const float* sr = S_out.data() + (size_t)i * M2;
        for (int j = 0; j < M2; j += step2) {
            if (M1 > 20 && M2 > 20 && std::fabs(ca[i] - cb[j]) < 0.08) continue;
            double w = wi * std::max(1e-4, (double)PB.occ[j]);
            double v = sr[j];
            if (v > mx) mx = v;
            samp.push_back({v, w});
        }
    }
    if (samp.size() >= 16) {
        double den = 0.0;
        for (const auto& q : samp) den += q.w;
        auto eval_cgf = [&](double b) -> double {
            double shift = b * mx, num = 0.0;
            for (const auto& q : samp) num += q.w * std::exp(b * q.s - shift);
            return std::log(std::max(num / std::max(den, 1e-30), 1e-300)) + shift;
        };
        double beta = 1.0;
        if (eval_cgf(0.15) >= 0.0) beta = 0.15;
        else if (eval_cgf(4.50) <= 0.0) beta = 4.50;
        else {
            double lo = 0.15, hi = 4.50;
            for (int it = 0; it < 36; ++it) {
                double mid = 0.5 * (lo + hi);
                if (eval_cgf(mid) < 0.0) lo = mid; else hi = mid;
                if (hi - lo < 1e-5) break;
            }
            beta = 0.5 * (lo + hi);
        }
        float bf = (float)beta;
        for (float& v : S_out) v *= bf;
    }
}

static AlignMap align_gotoh_free(
    const Profile& PA, const Profile& PB, const std::vector<float>& S,
    float d1, float e1, float d2, float e2
) {
    const int m = PA.M, n = PB.M;
    const float go1 = std::log(d1), ge1 = std::log(e1), gc1 = std::log(1.0f - e1);
    const float go2 = std::log(d2), ge2 = std::log(e2), gc2 = std::log(1.0f - e2);
    const float lmm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));
    static constexpr float NI = -1e28f;

    const auto& wa = PA.occ; const auto& wb = PB.occ;
    const auto& ga = PA.act_bet; const auto& gb = PB.act_bet;
    std::vector<float> giA(m), giB(n);
    for (int i = 0; i < m; ++i) giA[i] = std::max(0.0f, PA.act[i] - PA.occ[i]);
    for (int j = 0; j < n; ++j) giB[j] = std::max(0.0f, PB.act[j] - PB.occ[j]);

    const size_t cells = (size_t)m * n;
    std::vector<uint8_t> tb(cells);
    std::vector<float> pM(n + 1, NI), pX1(n + 1, NI), pX2(n + 1, NI), pY1(n + 1, NI), pY2(n + 1, NI);
    std::vector<float> cM(n + 1, NI), cX1(n + 1, NI), cX2(n + 1, NI), cY1(n + 1, NI), cY2(n + 1, NI);
    pM[0] = 0.0f;
    for (int j = 1; j <= n; ++j) { pY1[j] = 0.0f; pY2[j] = 0.0f; }

    for (int i = 1; i <= m; ++i) {
        const float wai = wa[i - 1], gia = giA[i - 1], gae = ga[i];
        const bool at_i_end = (i == m);
        cM[0] = NI; cY1[0] = cY2[0] = NI;
        cX1[0] = 0.0f; cX2[0] = 0.0f;
        const float* srow = S.data() + (size_t)(i - 1) * n;
        const size_t roff = (size_t)(i - 1) * n;
        {
            const float* __restrict pm  = pM.data();
            const float* __restrict px1 = pX1.data();
            const float* __restrict px2 = pX2.data();
            const float* __restrict py1 = pY1.data();
            const float* __restrict py2 = pY2.data();
            const float* __restrict wbp = wb.data();
            const float* __restrict gbp = gb.data();
            const float* __restrict gibp = giB.data();
            float* __restrict cm  = cM.data();
            float* __restrict cx1 = cX1.data();
            float* __restrict cx2 = cX2.data();
            uint8_t* __restrict trow = tb.data() + roff;
            #pragma omp simd
            for (int j = 1; j <= n; ++j) {
                const float wbj = wbp[j - 1], gib = gibp[j - 1];
                const float wm = wai * wbj;
                const float match_igap = (gia * wbj + wai * gib) * ge1;

                float v0 = pm[j - 1] + wm * lmm; uint8_t st = 0;
                float v1 = px1[j - 1] + wm * gc1; if (v1 > v0) { v0 = v1; st = 1; }
                float v2 = px2[j - 1] + wm * gc2; if (v2 > v0) { v0 = v2; st = 2; }
                float v3 = py1[j - 1] + wm * gc1; if (v3 > v0) { v0 = v3; st = 3; }
                float v4 = py2[j - 1] + wm * gc2; if (v4 > v0) { v0 = v4; st = 4; }
                cm[j] = v0 + wm * srow[j - 1] + match_igap;

                const float gbe = (j == n) ? 0.0f : gbp[j];
                const float x_o1 = wai * gbe * go1, x_e1 = wai * gbe * ge1;
                const float x_o2 = wai * gbe * go2, x_e2 = wai * gbe * ge2;
                const float xm1 = pm[j] + x_o1, xx1 = px1[j] + x_e1;
                if (xm1 >= xx1) cx1[j] = xm1; else { cx1[j] = xx1; st |= 8u; }
                const float xm2 = pm[j] + x_o2, xx2 = px2[j] + x_e2;
                if (xm2 >= xx2) cx2[j] = xm2; else { cx2[j] = xx2; st |= 16u; }
                trow[j - 1] = st;
            }
            float* __restrict cy1 = cY1.data();
            float* __restrict cy2 = cY2.data();
            const float gae_eff = at_i_end ? 0.0f : gae;
            float prev_y1 = NI, prev_y2 = NI;
            for (int j = 1; j <= n; ++j) {
                const float wbj = wbp[j - 1];
                const float y_o1 = wbj * gae_eff * go1, y_e1 = wbj * gae_eff * ge1;
                const float y_o2 = wbj * gae_eff * go2, y_e2 = wbj * gae_eff * ge2;
                const float cm_prev = cm[j - 1];
                uint8_t c_or = 0;
                const float ym1 = cm_prev + y_o1, yy1 = prev_y1 + y_e1;
                if (ym1 >= yy1) prev_y1 = ym1; else { prev_y1 = yy1; c_or |= 32u; }
                const float ym2 = cm_prev + y_o2, yy2 = prev_y2 + y_e2;
                if (ym2 >= yy2) prev_y2 = ym2; else { prev_y2 = yy2; c_or |= 64u; }
                cy1[j] = prev_y1;
                cy2[j] = prev_y2;
                trow[j - 1] |= c_or;
            }
        }
        std::swap(pM, cM); std::swap(pX1, cX1); std::swap(pX2, cX2); std::swap(pY1, cY1); std::swap(pY2, cY2);
    }

    int st = 0; float best = pM[n];
    if (pX1[n] > best) { best = pX1[n]; st = 1; }
    if (pX2[n] > best) { best = pX2[n]; st = 2; }
    if (pY1[n] > best) { best = pY1[n]; st = 3; }
    if (pY2[n] > best) { best = pY2[n]; st = 4; }

    std::vector<int> mate(m, -1);
    int i = m, j = n;
    while (i > 0 && j > 0) {
        size_t idx = (size_t)(i - 1) * n + (j - 1);
        const uint8_t code = tb[idx];
        if (st == 0) { mate[i - 1] = j - 1; st = (int)(code & 7u); --i; --j; }
        else if (st == 1) { st = (code & 8u) ? 1 : 0; --i; }
        else if (st == 2) { st = (code & 16u) ? 2 : 0; --i; }
        else if (st == 3) { st = (code & 32u) ? 3 : 0; --j; }
        else { st = (code & 64u) ? 4 : 0; --j; }
    }
    return mate_to_map(mate, m, n);
}

static Profile merge_profiles(const Profile& PA, const Profile& PB, const AlignMap& am) {
    Profile C;
    const int M = am.M, A = PA.A, D = PA.D;
    C.M = M; C.A = A; C.D = D; C.W = PA.W + PB.W;

    std::vector<double> w_res(M, 0.0);
    C.w_start.assign(M, 0.0f);
    C.w_end.assign(M, 0.0f);
    C.paa.assign((size_t)M * A, 0.0f);
    if (!PA.p3d.empty() && !PB.p3d.empty()) C.p3d.assign((size_t)M * 20, 0.0f);
    if (!PA.pps.empty() && !PB.pps.empty()) C.pps.assign((size_t)M * 20, 0.0f);
    if (D > 0 && !PA.emb.empty() && !PB.emb.empty()) C.emb.assign((size_t)M * D, 0.0f);

    auto add_side = [&](const Profile& P, const std::vector<int>& map) {
        for (int i = 0; i < P.M; ++i) {
            int o = map[i];
            double wi = P.W * (double)P.occ[i];
            w_res[o] += wi;
            C.w_start[o] += P.w_start[i];
            C.w_end[o] += P.w_end[i];
            float wf = (float)wi;
            const float* pa = P.paa.data() + (size_t)i * A;
            float* ca = C.paa.data() + (size_t)o * A;
            for (int a = 0; a < A; ++a) ca[a] += wf * pa[a];
            if (!C.p3d.empty()) {
                const float* p3 = P.p3d.data() + (size_t)i * 20;
                float* c3 = C.p3d.data() + (size_t)o * 20;
                for (int a = 0; a < 20; ++a) c3[a] += wf * p3[a];
            }
            if (!C.pps.empty()) {
                const float* pp = P.pps.data() + (size_t)i * 20;
                float* cp = C.pps.data() + (size_t)o * 20;
                for (int a = 0; a < 20; ++a) cp[a] += wf * pp[a];
            }
            if (!C.emb.empty()) {
                const float* pe = P.emb.data() + (size_t)i * D;
                float* ce = C.emb.data() + (size_t)o * D;
                #pragma omp simd
                for (int d = 0; d < D; ++d) ce[d] += wf * pe[d];
            }
        }
    };
    add_side(PA, am.a2o);
    add_side(PB, am.b2o);

    C.occ.resize(M);
    const double invW = C.W > 1e-12 ? (1.0 / C.W) : 0.0;
    for (int o = 0; o < M; ++o) {
        C.occ[o] = (float)(w_res[o] * invW);
        float invr = w_res[o] > 1e-12 ? (float)(1.0 / w_res[o]) : 0.0f;
        float* ca = C.paa.data() + (size_t)o * A;
        for (int a = 0; a < A; ++a) ca[a] *= invr;
        if (!C.p3d.empty()) {
            float* c3 = C.p3d.data() + (size_t)o * 20;
            for (int a = 0; a < 20; ++a) c3[a] *= invr;
        }
        if (!C.pps.empty()) {
            float* cp = C.pps.data() + (size_t)o * 20;
            for (int a = 0; a < 20; ++a) cp[a] *= invr;
        }
        if (!C.emb.empty()) {
            float* ce = C.emb.data() + (size_t)o * D;
            double n2 = 0.0;
            for (int d = 0; d < D; ++d) n2 += (double)ce[d] * ce[d];
            float invn = n2 > 1e-12 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
            for (int d = 0; d < D; ++d) ce[d] *= invn;
        }
    }
    C.compute_act();
    return C;
}

static int bka_bucket_align_impl(
    int N, const int64_t* off, const uint8_t* aa, const float* q3,
    const float* z32, const uint16_t* z16, const float* qp,
    int A, int D, const float* pi_seq, const float* M_seq, const float* M_3di,
    const int* mg_a, const int* mg_b,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    float em_d1, float em_e1, float em_d2, float em_e2,
    int right_pack, int* out_col
) {
    if (N <= 0) return 0;
    if (N == 1) {
        int L = (int)(off[1] - off[0]);
        for (int r = 0; r < L; ++r) out_col[off[0] + r] = r;
        return L;
    }

    const float d1 = std::clamp(em_d1, 1e-5f, 0.24f);
    const float d2 = std::clamp(em_d2, 1e-6f, 0.12f);
    const float e1 = std::clamp(em_e1, 0.02f, 0.985f);
    const float e2 = std::clamp(em_e2, 0.50f, 0.995f);
    float inv_pi[32];
    for (int a = 0; a < A; ++a) inv_pi[a] = 1.0f / std::max(pi_seq[a], 1e-6f);

    const int nm = N - 1;
    std::vector<int> lev(N + nm, 0);
    int max_lev = 0;
    for (int k = 0; k < nm; ++k) {
        lev[N + k] = 1 + std::max(lev[mg_a[k]], lev[mg_b[k]]);
        max_lev = std::max(max_lev, lev[N + k]);
    }
    std::vector<std::vector<int>> by_lev(max_lev + 1);
    for (int k = 0; k < nm; ++k) by_lev[lev[N + k]].push_back(k);

    static constexpr int MAX_BLK = 12;
    struct Block {
        Profile P;
        uint64_t hash = 0;
        long long tot_res = 0;
        std::vector<int> seqs;
        std::vector<std::vector<int>> scols;
        std::vector<float> sig; // L2-normalized mean embedding (protein) or residue composition (DNA/RNA)
    };

    auto block_sig = [&](const Profile& P) -> std::vector<float> {
        const bool use_e = (!P.emb.empty() && D > 0);
        const int dim = use_e ? D : A;
        std::vector<float> v(dim, 0.0f);
        for (int c = 0; c < P.M; ++c) {
            float w = P.occ[c];
            const float* src = use_e ? (P.emb.data() + (size_t)c * D) : (P.paa.data() + (size_t)c * A);
            for (int d = 0; d < dim; ++d) v[d] += w * src[d];
        }
        double nrm = 0.0;
        for (float x : v) nrm += (double)x * x;
        nrm = std::sqrt(std::max(nrm, 1e-12));
        for (float& x : v) x = (float)(x / nrm);
        return v;
    };

    auto cos_blk = [](const Block& a, const Block& b) -> float {
        if (a.sig.size() != b.sig.size() || a.sig.empty()) return 0.0f;
        float s = 0.0f;
        for (size_t d = 0; d < a.sig.size(); ++d) s += a.sig[d] * b.sig[d];
        return s;
    };

    // Karlin-Altschul homology test at family-wise level alpha = 0.05 with Gartner-Ellis
    // block-cumulant root scaling (lambda_w <= 1): commits merge iff lambda * H_raw >= ln(20 * m * n * C(N,2)).
    // Pairs with m * n > 32,000,000 use exact Myers-Miller linear-space global alignment (O(min(m, n)) RAM).
    // Shared Karlin-Altschul homology acceptance test (FWER alpha = 0.05 with Gartner-Ellis
    // block-cumulant scaling lambda_w <= 1). Used identically by both dense (<= 32M cells) and
    // exact Myers-Miller linear-space (> 32M cells) paths.
    auto run_ka_acceptance = [&](int m, int n, float H_raw, int d_hsp,
                                 auto&& eval_s, auto&& run_align, AlignMap& am_out) -> bool {
        const double ka_thresh = std::log(20.0 * (double)std::max(4LL, (long long)m * (long long)n)
                                               * (double)std::max(1LL, (long long)N * (N - 1) / 2));
        if ((double)H_raw < ka_thresh) return false;

        const int max_w = std::min(24, std::max(1, std::min(m, n) / 4));
        std::vector<double> ysamp;
        ysamp.reserve(4096);

        auto eval_lam_eff = [&](const int* path_j_ptr, double& out_max_y4) -> double {
            double lam = 1.0;
            out_max_y4 = -1e30;
            for (int w = 1; w <= max_w; ++w) {
                const int mr = m - w + 1, nr = n - w + 1;
                if (mr <= 0 || nr <= 0) break;
                const int excl = std::max(2, w / 2);
                const int step = std::max(1, (int)std::sqrt((double)mr * (double)nr / 4096.0));
                ysamp.clear();
                double y_max = -1e30, y_sum = 0.0;
                int n_pos = 0;
                const int mid_off = w / 2;
                for (int i = 0; i < mr; i += step) {
                    const int pji = path_j_ptr ? path_j_ptr[i + mid_off] : ((i + mid_off) - d_hsp);
                    for (int j = 0; j < nr; j += step) {
                        if (std::abs((j + mid_off) - pji) <= excl) continue;
                        if (w == 1 && std::abs((i - j) - d_hsp) <= 2) continue;
                        double acc = 0.0;
                        for (int s = 0; s < w; ++s) acc += (double)eval_s(i + s, j + s);
                        ysamp.push_back(acc);
                        y_sum += acc;
                        if (acc > 0.0) ++n_pos;
                        if (acc > y_max) y_max = acc;
                    }
                }
                if (w == 4 && y_max > out_max_y4) out_max_y4 = y_max;
                const int ns = (int)ysamp.size();
                if (ns < 64 || (w > 1 && n_pos < 16) || y_sum >= 0.0) break;
                double lo = 1e-4, hi = lam;
                const double inv_ns = 1.0 / (double)ns;
                auto eval_cgf = [&](double b) -> double {
                    double sh = b * y_max, acc = 0.0;
                    for (double y : ysamp) acc += std::exp(b * y - sh);
                    return std::log(std::max(acc * inv_ns, 1e-300)) + sh;
                };
                if (eval_cgf(lo) < 0.0 && eval_cgf(hi) >= 0.0) {
                    for (int it = 0; it < 24; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (eval_cgf(mid) < 0.0) lo = mid; else hi = mid;
                    }
                    double lw = 0.5 * (lo + hi);
                    if (lw < lam) lam = lw;
                }
                if (lam * (double)H_raw < ka_thresh) return lam;
            }
            return lam;
        };

        // Step 2a: fast single-diagonal d_hsp test before running 5-state Gotoh DP
        double max_y4 = -1e30;
        double lam_d = eval_lam_eff(nullptr, max_y4);
        if (lam_d * (double)H_raw >= ka_thresh) {
            am_out = run_align();
            return true;
        }
        // Step 2b: secondary gapped segment outside d_hsp must at least pay gap-open cost -log(max(d1, d2))
        if (max_y4 + std::log((double)std::max(d1, d2)) <= 0.0) return false;

        AlignMap cand_am = run_align();
        std::vector<int> o2b(cand_am.M, -1);
        for (int j = 0; j < n; ++j) if (cand_am.b2o[j] >= 0 && cand_am.b2o[j] < cand_am.M) o2b[cand_am.b2o[j]] = j;
        int cur_b = 0;
        std::vector<int> next_b(cand_am.M, n - 1), prev_b(cand_am.M, 0);
        for (int o = 0; o < cand_am.M; ++o) {
            if (o2b[o] >= 0) cur_b = o2b[o];
            prev_b[o] = cur_b;
        }
        cur_b = n - 1;
        for (int o = cand_am.M - 1; o >= 0; --o) {
            if (o2b[o] >= 0) cur_b = o2b[o];
            next_b[o] = cur_b;
        }
        std::vector<int> path_j(m, 0);
        for (int i = 0; i < m; ++i) {
            int o = cand_am.a2o[i];
            path_j[i] = (o >= 0 && o < cand_am.M) ? ((prev_b[o] + next_b[o]) / 2) : (int)((long long)i * n / std::max(1, m));
        }
        double dummy_y4 = 0.0;
        double lam_p = eval_lam_eff(path_j.data(), dummy_y4);
        if (lam_p * (double)H_raw < ka_thresh) return false;

        am_out = std::move(cand_am);
        return true;
    };

    // Exact linear-space (> 32M cells) insert-pair aligner:
    //   - Exact 64-row-tiled O(min(m, n))-RAM embedding normalization (bit-exact with score_profiles)
    //   - Exact 64-row-tiled O(min(m, n))-RAM 2-row HSP scan
    //   - Exact Myers-Miller (1988) divide-and-conquer linear-space 5-state bi-affine Gotoh
    // Zero band heuristics or starting-width constants; produces the exact optimal global alignment
    // matching align_gotoh_free on DNA and protein inserts including repeats, rotations, and long gaps.
    auto try_bka_merge_linear = [&](const Profile& PA_in, const Profile& PB_in, AlignMap& am_out) -> bool {
        const bool swapped = (PB_in.M > PA_in.M);
        const Profile& PA = swapped ? PB_in : PA_in;
        const Profile& PB = swapped ? PA_in : PB_in;
        const int m = PA.M, n = PB.M; // Always n <= m -> O(min(m, n)) working memory!
        if (m <= 0 || n <= 0) return false;

        std::vector<float> U_seq, U_3di, U_pssm;
        if (w_seq > 0.0f && M_seq) {
            U_seq.resize((size_t)m * A);
            for (int i = 0; i < m; ++i) {
                const float* pa = PA.paa.data() + (size_t)i * A;
                float* ui = U_seq.data() + (size_t)i * A;
                for (int b = 0; b < A; ++b) {
                    float acc = 0.0f;
                    for (int a = 0; a < A; ++a) acc += pa[a] * M_seq[(size_t)a * A + b];
                    ui[b] = acc;
                }
            }
        }
        if (w_3di > 0.0f && M_3di && !PA.p3d.empty() && !PB.p3d.empty()) {
            U_3di.resize((size_t)m * 20);
            for (int i = 0; i < m; ++i) {
                const float* pa = PA.p3d.data() + (size_t)i * 20;
                float* ui = U_3di.data() + (size_t)i * 20;
                for (int b = 0; b < 20; ++b) {
                    float acc = 0.0f;
                    for (int a = 0; a < 20; ++a) acc += pa[a] * M_3di[(size_t)a * 20 + b];
                    ui[b] = acc;
                }
            }
        }
        if (w_pssm > 0.0f && A == 20 && !PA.pps.empty() && !PB.pps.empty()) {
            U_pssm.resize((size_t)m * 20);
            for (int i = 0; i < m; ++i) {
                const float* pa = PA.pps.data() + (size_t)i * 20;
                float* ui = U_pssm.data() + (size_t)i * 20;
                for (int a = 0; a < 20; ++a) ui[a] = pa[a] * inv_pi[a];
            }
        }

        // Exact full-matrix weighted Jacobi-Sinkhorn EBA + 3-mer Shannon EVT in O(min(m, n)) RAM using 64-row GEMM tiles (identical to score_profiles!)
        const bool use_emb = (w_emb > 0.0f && D > 0 && !PA.emb.empty() && !PB.emb.empty());
        const int HTILE = 64;
        std::vector<float> rmu, rinv, cmu, cinv, s_alpha, s_beta, rmu2, rinv2, cmu2, cinv2;
        float we_mm = w_emb;
        std::vector<float> t_tile((size_t)(HTILE + 2) * n);
        if (use_emb) {
            rmu.assign(m, 0.0f); rinv.assign(m, 1.0f);
            cmu.assign(n, 0.0f); cinv.assign(n, 1.0f);
            s_alpha.assign(m, 0.0f); s_beta.assign(n, 0.0f);
            rmu2.assign(m, 0.0f); rinv2.assign(m, 1.0f);
            cmu2.assign(n, 0.0f); cinv2.assign(n, 1.0f);
            std::vector<double> wa_e(m), wb_e(n);
            double swa = 0.0, swb = 0.0;
            for (int i = 0; i < m; ++i) { wa_e[i] = std::max(1e-4, (double)PA.occ[i]); swa += wa_e[i]; }
            for (int j = 0; j < n; ++j) { wb_e[j] = std::max(1e-4, (double)PB.occ[j]); swb += wb_e[j]; }

            // Pass 1: pre-Sinkhorn occupancy-weighted row/col mean & std
            std::vector<double> csum(n, 0.0), csum2(n, 0.0);
            for (int i0 = 0; i0 < m; i0 += HTILE) {
                const int rows = std::min(HTILE, m - i0);
                msa_gemm_nt(PA.emb.data() + (size_t)i0 * D, PB.emb.data(), t_tile.data(), rows, n, D);
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    const float* er = t_tile.data() + (size_t)r * n;
                    double rs = 0.0, rs2 = 0.0, wi = wa_e[i];
                    for (int j = 0; j < n; ++j) {
                        double v = er[j], wj = wb_e[j];
                        rs += wj * v; rs2 += wj * v * v;
                        csum[j] += wi * v; csum2[j] += wi * v * v;
                    }
                    double mu = rs / swb;
                    rmu[i] = (float)mu;
                    rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, rs2 / swb - mu * mu)));
                }
            }
            for (int j = 0; j < n; ++j) {
                double mu = csum[j] / swa;
                cmu[j] = (float)mu;
                cinv[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csum2[j] / swa - mu * mu)));
            }

            // Pass 2: exact 1-step Jacobi Asymmetric-Capacity Log-Sinkhorn dual potentials (s_alpha, s_beta)
            const int M_max = std::max({1, m, n});
            const float log_mmax = std::log((float)M_max);
            const int row_slack = std::max(0, m - n), col_slack = std::max(0, n - m);
            const float log_rslack = (row_slack > 0) ? std::log((float)row_slack) : -1e30f;
            const float log_cslack = (col_slack > 0) ? std::log((float)col_slack) : -1e30f;
            std::vector<float> cmax_v(n, (col_slack > 0) ? log_cslack : -1e30f);
            for (int i0 = 0; i0 < m; i0 += HTILE) {
                const int rows = std::min(HTILE, m - i0);
                msa_gemm_nt(PA.emb.data() + (size_t)i0 * D, PB.emb.data(), t_tile.data(), rows, n, D);
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    float* er = t_tile.data() + (size_t)r * n;
                    const float rm = rmu[i], ri = rinv[i];
                    float rmx = (row_slack > 0) ? log_rslack : -1e30f;
                    for (int j = 0; j < n; ++j) {
                        float zv = 0.5f * ((er[j] - rm) * ri + (er[j] - cmu[j]) * cinv[j]);
                        er[j] = zv;
                        if (zv > rmx) rmx = zv;
                        if (zv > cmax_v[j]) cmax_v[j] = zv;
                    }
                    double racc = (row_slack > 0) ? (double)std::exp(log_rslack - rmx) : 0.0;
                    for (int j = 0; j < n; ++j) racc += (double)std::exp(er[j] - rmx);
                    s_alpha[i] = 0.5f * (rmx + (float)std::log(std::max(racc, 1e-30)) - log_mmax);
                }
            }
            std::vector<double> col_acc(n, 0.0);
            if (col_slack > 0) for (int j = 0; j < n; ++j) col_acc[j] = (double)std::exp(log_cslack - cmax_v[j]);
            std::fill(csum.begin(), csum.end(), 0.0);
            std::fill(csum2.begin(), csum2.end(), 0.0);
            for (int i0 = 0; i0 < m; i0 += HTILE) {
                const int rows = std::min(HTILE, m - i0);
                msa_gemm_nt(PA.emb.data() + (size_t)i0 * D, PB.emb.data(), t_tile.data(), rows, n, D);
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    const float* er = t_tile.data() + (size_t)r * n;
                    const float rm = rmu[i], ri = rinv[i];
                    for (int j = 0; j < n; ++j) {
                        float zv = 0.5f * ((er[j] - rm) * ri + (er[j] - cmu[j]) * cinv[j]);
                        col_acc[j] += (double)std::exp(zv - cmax_v[j]);
                    }
                }
            }
            for (int j = 0; j < n; ++j) s_beta[j] = 0.5f * (cmax_v[j] + (float)std::log(std::max(col_acc[j], 1e-30)) - log_mmax);

            // Pass 3: post-Sinkhorn occupancy-weighted row/col mean & std
            for (int i0 = 0; i0 < m; i0 += HTILE) {
                const int rows = std::min(HTILE, m - i0);
                msa_gemm_nt(PA.emb.data() + (size_t)i0 * D, PB.emb.data(), t_tile.data(), rows, n, D);
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    const float* er = t_tile.data() + (size_t)r * n;
                    const float rm = rmu[i], ri = rinv[i], ai = s_alpha[i];
                    double rs = 0.0, rs2 = 0.0, wi = wa_e[i];
                    for (int j = 0; j < n; ++j) {
                        float u = 0.5f * ((er[j] - rm) * ri + (er[j] - cmu[j]) * cinv[j]) - (ai + s_beta[j]);
                        double wj = wb_e[j];
                        rs += wj * (double)u; rs2 += wj * (double)u * u;
                        csum[j] += wi * (double)u; csum2[j] += wi * (double)u * u;
                    }
                    double mu = rs / swb;
                    rmu2[i] = (float)mu;
                    rinv2[i] = (float)(1.0 / std::sqrt(std::max(1e-6, rs2 / swb - mu * mu)));
                }
            }
            for (int j = 0; j < n; ++j) {
                double mu = csum[j] / swa;
                cmu2[j] = (float)mu;
                cinv2[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csum2[j] / swa - mu * mu)));
            }

            // Pass 4: exact 3-mer diagonal Shannon EVT weight using (HTILE + 2)-row overlapping tiles
            if (m >= 2 && n >= 2) {
                const bool use_d3 = (m >= 3 && n >= 3);
                const int d1 = use_d3 ? (m - 2) : m, d2 = use_d3 ? (n - 2) : n;
                const double inv_d1 = 1.0 / (double)std::max(1, d1), inv_d2 = 1.0 / (double)std::max(1, d2);
                const float tau_r = std::sqrt(2.0f * std::log((float)std::max(2, d2)));
                const float tau_c = std::sqrt(2.0f * std::log((float)std::max(2, d1)));
                const float inv_rt3 = 0.5773502691896258f;
                std::vector<float> cmx_d3(d2, -1e30f);
                double sum_er = 0.0;
                for (int i0 = 0; i0 < d1; i0 += HTILE) {
                    const int rows_d1 = std::min(HTILE, d1 - i0);
                    const int gemm_rows = use_d3 ? (rows_d1 + 2) : rows_d1;
                    msa_gemm_nt(PA.emb.data() + (size_t)i0 * D, PB.emb.data(), t_tile.data(), gemm_rows, n, D);
                    for (int r = 0; r < gemm_rows; ++r) {
                        const int i = i0 + r;
                        float* er = t_tile.data() + (size_t)r * n;
                        const float rm = rmu[i], ri = rinv[i], ai = s_alpha[i], rm2 = rmu2[i], ri2 = rinv2[i];
                        for (int j = 0; j < n; ++j) {
                            float u = 0.5f * ((er[j] - rm) * ri + (er[j] - cmu[j]) * cinv[j]) - (ai + s_beta[j]);
                            er[j] = 0.5f * ((u - rm2) * ri2 + (u - cmu2[j]) * cinv2[j]);
                        }
                    }
                    for (int r = 0; r < rows_d1; ++r) {
                        float rmx = -1e30f;
                        if (use_d3) {
                            const float* r0 = t_tile.data() + (size_t)r * n;
                            const float* r1 = t_tile.data() + (size_t)(r + 1) * n;
                            const float* r2 = t_tile.data() + (size_t)(r + 2) * n;
                            for (int j = 0; j < d2; ++j) {
                                float v = (r0[j] + r1[j + 1] + r2[j + 2]) * inv_rt3;
                                if (v > rmx) rmx = v;
                                if (v > cmx_d3[j]) cmx_d3[j] = v;
                            }
                        } else {
                            const float* r0 = t_tile.data() + (size_t)r * n;
                            for (int j = 0; j < d2; ++j) {
                                float v = r0[j];
                                if (v > rmx) rmx = v;
                                if (v > cmx_d3[j]) cmx_d3[j] = v;
                            }
                        }
                        if (rmx > tau_r) sum_er += (double)(rmx - tau_r);
                    }
                }
                double sum_ec = 0.0;
                for (int j = 0; j < d2; ++j) if (cmx_d3[j] > tau_c) sum_ec += (double)(cmx_d3[j] - tau_c);
                we_mm = w_emb * (float)std::log1p(sum_er * inv_d1 + sum_ec * inv_d2);
            }
            t_tile.resize((size_t)HTILE * n);
        }

        auto eval_raw = [&](int i, int j) -> float {
            float v = 0.0f;
            if (use_emb) {
                const float* ea = PA.emb.data() + (size_t)i * D;
                const float* eb = PB.emb.data() + (size_t)j * D;
                float c = 0.0f;
                #pragma omp simd reduction(+:c)
                for (int d = 0; d < D; ++d) c += ea[d] * eb[d];
                float u = 0.5f * ((c - rmu[i]) * rinv[i] + (c - cmu[j]) * cinv[j]) - (s_alpha[i] + s_beta[j]);
                float z2 = 0.5f * ((u - rmu2[i]) * rinv2[i] + (u - cmu2[j]) * cinv2[j]);
                v += we_mm * (z2 - 0.5f);
            }
            if (!U_seq.empty()) {
                const float* ua = U_seq.data() + (size_t)i * A;
                const float* pb = PB.paa.data() + (size_t)j * A;
                float acc = 0.0f; for (int a = 0; a < A; ++a) acc += ua[a] * pb[a];
                v += w_seq * std::log(std::max(acc, 1e-12f));
            }
            if (!U_3di.empty()) {
                const float* ua = U_3di.data() + (size_t)i * 20;
                const float* pb = PB.p3d.data() + (size_t)j * 20;
                float acc = 0.0f; for (int a = 0; a < 20; ++a) acc += ua[a] * pb[a];
                v += w_3di * std::log(std::max(acc, 1e-12f));
            }
            if (!U_pssm.empty()) {
                const float* ua = U_pssm.data() + (size_t)i * 20;
                const float* pb = PB.pps.data() + (size_t)j * 20;
                float acc = 0.0f; for (int a = 0; a < 20; ++a) acc += ua[a] * pb[a];
                v += w_pssm * std::log(std::max(acc, 1e-12f));
            }
            return v;
        };

        // 1. Exact same weighted off-diagonal Karlin-Altschul beta calibration on 64x64 grid
        std::vector<double> ca(m), cb(n);
        double sa = 0.0, sb = 0.0;
        for (int i = 0; i < m; ++i) { sa += std::max(1e-4, (double)PA.occ[i]); ca[i] = sa; }
        for (int j = 0; j < n; ++j) { sb += std::max(1e-4, (double)PB.occ[j]); cb[j] = sb; }
        for (int i = 0; i < m; ++i) ca[i] /= sa;
        for (int j = 0; j < n; ++j) cb[j] /= sb;
        int step1 = std::max(1, m / 64), step2 = std::max(1, n / 64);
        double mx = -1e30;
        struct Samp { double s, w; };
        std::vector<Samp> samp;
        samp.reserve(4096);
        for (int i = 0; i < m; i += step1) {
            double wi = std::max(1e-4, (double)PA.occ[i]);
            for (int j = 0; j < n; j += step2) {
                if (m > 20 && n > 20 && std::fabs(ca[i] - cb[j]) < 0.08) continue;
                double w = wi * std::max(1e-4, (double)PB.occ[j]);
                double v = (double)eval_raw(i, j);
                if (v > mx) mx = v;
                samp.push_back({v, w});
            }
        }
        float bf = 1.0f;
        if (samp.size() >= 16) {
            double den = 0.0;
            for (const auto& q : samp) den += q.w;
            auto eval_cgf = [&](double b) -> double {
                double shift = b * mx, num = 0.0;
                for (const auto& q : samp) num += q.w * std::exp(b * q.s - shift);
                return std::log(std::max(num / std::max(den, 1e-30), 1e-300)) + shift;
            };
            double beta = 1.0;
            if (eval_cgf(0.15) >= 0.0) beta = 0.15;
            else if (eval_cgf(4.50) <= 0.0) beta = 4.50;
            else {
                double lo = 0.15, hi = 4.50;
                for (int it = 0; it < 36; ++it) {
                    double mid = 0.5 * (lo + hi);
                    if (eval_cgf(mid) < 0.0) lo = mid; else hi = mid;
                    if (hi - lo < 1e-5) break;
                }
                beta = 0.5 * (lo + hi);
            }
            bf = (float)beta;
        }
        auto eval_s = [&](int i, int j) -> float { return bf * eval_raw(i, j); };

        // Helper: fill a (rows x cols) score tile for PA[i0..i0+rows-1] x PB[j0..j0+cols-1] using SIMD GEMM!
        auto fill_score_tile = [&](int i0, int rows, int j0, int cols, std::vector<float>& s_out, std::vector<float>& tmp) {
            const size_t tsz = (size_t)rows * cols;
            if (s_out.size() < tsz) s_out.resize(tsz);
            if (tmp.size() < tsz) tmp.resize(tsz);
            std::fill(s_out.begin(), s_out.begin() + tsz, 0.0f);
            if (use_emb) {
                msa_gemm_nt(PA.emb.data() + (size_t)i0 * D, PB.emb.data() + (size_t)j0 * D, tmp.data(), rows, cols, D);
                for (int r = 0; r < rows; ++r) {
                    const int i_abs = i0 + r;
                    const float m1 = rmu[i_abs], iv1 = rinv[i_abs], ai = s_alpha[i_abs];
                    const float m2 = rmu2[i_abs], iv2 = rinv2[i_abs];
                    const float* er = tmp.data() + (size_t)r * cols;
                    float* sr = s_out.data() + (size_t)r * cols;
                    #pragma omp simd
                    for (int c = 0; c < cols; ++c) {
                        const int j_abs = j0 + c;
                        const float u = 0.5f * ((er[c] - m1) * iv1 + (er[c] - cmu[j_abs]) * cinv[j_abs]) - (ai + s_beta[j_abs]);
                        const float z2 = 0.5f * ((u - m2) * iv2 + (u - cmu2[j_abs]) * cinv2[j_abs]);
                        sr[c] += we_mm * (z2 - 0.5f);
                    }
                }
            }
            if (!U_seq.empty()) {
                msa_gemm_nt(U_seq.data() + (size_t)i0 * A, PB.paa.data() + (size_t)j0 * A, tmp.data(), rows, cols, A);
                #pragma omp simd
                for (size_t k = 0; k < tsz; ++k) s_out[k] += w_seq * std::log(std::max(tmp[k], 1e-12f));
            }
            if (!U_3di.empty()) {
                msa_gemm_nt(U_3di.data() + (size_t)i0 * 20, PB.p3d.data() + (size_t)j0 * 20, tmp.data(), rows, cols, 20);
                #pragma omp simd
                for (size_t k = 0; k < tsz; ++k) s_out[k] += w_3di * std::log(std::max(tmp[k], 1e-12f));
            }
            if (!U_pssm.empty()) {
                msa_gemm_nt(U_pssm.data() + (size_t)i0 * 20, PB.pps.data() + (size_t)j0 * 20, tmp.data(), rows, cols, 20);
                #pragma omp simd
                for (size_t k = 0; k < tsz; ++k) s_out[k] += w_pssm * std::log(std::max(tmp[k], 1e-12f));
            }
            #pragma omp simd
            for (size_t k = 0; k < tsz; ++k) s_out[k] *= bf;
        };

        // 2. Exact unbanded 64-row-tiled O(n)-RAM ungapped HSP scan
        std::vector<float> hsp_p(n + 1, 0.0f), hsp_c(n + 1, 0.0f), s_tile((size_t)HTILE * n);
        float H_raw = 0.0f;
        int d_hsp = 0;
        for (int i0 = 0; i0 < m; i0 += HTILE) {
            const int rows = std::min(HTILE, m - i0);
            fill_score_tile(i0, rows, 0, n, s_tile, t_tile);
            for (int r = 0; r < rows; ++r) {
                const int i = i0 + r;
                const float* sr = s_tile.data() + (size_t)r * n;
                hsp_c[0] = 0.0f;
                for (int j = 0; j < n; ++j) {
                    float v = hsp_p[j] + sr[j];
                    if (v < 0.0f) v = 0.0f;
                    hsp_c[j + 1] = v;
                    if (v > H_raw) { H_raw = v; d_hsp = i - j; }
                }
                std::swap(hsp_p, hsp_c);
            }
        }

        // 3. Exact Myers-Miller (1988) linear-space 5-state bi-affine Gotoh (free end-gaps, O(min(m, n)) RAM!)
        auto align_gotoh_free_linear = [&]() -> AlignMap {
            const float go1 = std::log(d1), ge1 = std::log(e1), gc1 = std::log(1.0f - e1);
            const float go2 = std::log(d2), ge2 = std::log(e2), gc2 = std::log(1.0f - e2);
            const float lmm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));
            static constexpr float NI = -1e28f;
            const auto& wa = PA.occ; const auto& wb = PB.occ;
            const auto& ga = PA.act_bet; const auto& gb = PB.act_bet;
            std::vector<float> giA(m), giB(n);
            for (int i = 0; i < m; ++i) giA[i] = std::max(0.0f, PA.act[i] - PA.occ[i]);
            for (int j = 0; j < n; ++j) giB[j] = std::max(0.0f, PB.act[j] - PB.occ[j]);

            auto x_costs = [&](int i, int j, float& xo1, float& xe1, float& xo2, float& xe2) {
                if (j == 0 || j == n) { xo1 = xe1 = xo2 = xe2 = 0.0f; }
                else {
                    const float wai = wa[i - 1], gbe = gb[j];
                    xo1 = wai * gbe * go1; xe1 = wai * gbe * ge1;
                    xo2 = wai * gbe * go2; xe2 = wai * gbe * ge2;
                }
            };
            auto y_costs = [&](int i, int j, float& yo1, float& ye1, float& yo2, float& ye2) {
                if (i == 0 || i == m) { yo1 = ye1 = yo2 = ye2 = 0.0f; }
                else {
                    const float wbj = wb[j - 1], gae = ga[i];
                    yo1 = wbj * gae * go1; ye1 = wbj * gae * ge1;
                    yo2 = wbj * gae * go2; ye2 = wbj * gae * ge2;
                }
            };

            std::vector<int> mate(m, -1);
            std::vector<float> st_buf, tmp_buf;

            // Exact dense base case for sub-rectangle [i0..i1] x [j0..j1] (st_out == -1 means free choice of {0..4})
            auto solve_dense_sub = [&](int i0, int i1, int j0, int j1, int st_in, int st_out) {
                const int sm = i1 - i0, sn = j1 - j0;
                if (sm <= 0 || sn <= 0) return;
                std::vector<float> S_sub;
                fill_score_tile(i0, sm, j0, sn, S_sub, tmp_buf);
                std::vector<uint8_t> tb((size_t)(sm + 1) * (sn + 1), 0);
                std::vector<float> pM(sn + 1, NI), pX1(sn + 1, NI), pX2(sn + 1, NI), pY1(sn + 1, NI), pY2(sn + 1, NI);
                std::vector<float> cM(sn + 1, NI), cX1(sn + 1, NI), cX2(sn + 1, NI), cY1(sn + 1, NI), cY2(sn + 1, NI);
                if (st_in == 0) pM[0] = 0.0f;
                else if (st_in == 1) pX1[0] = 0.0f;
                else if (st_in == 2) pX2[0] = 0.0f;
                else if (st_in == 3) pY1[0] = 0.0f;
                else pY2[0] = 0.0f;
                // Row i0 horizontal sweep (j = j0+1 .. j1)
                for (int jj = 1; jj <= sn; ++jj) {
                    float yo1, ye1, yo2, ye2;
                    y_costs(i0, j0 + jj, yo1, ye1, yo2, ye2);
                    uint8_t st = 0;
                    float ym1 = pM[jj - 1] + yo1, yy1 = pY1[jj - 1] + ye1;
                    if (ym1 >= yy1) pY1[jj] = ym1; else { pY1[jj] = yy1; st |= 32u; }
                    float ym2 = pM[jj - 1] + yo2, yy2 = pY2[jj - 1] + ye2;
                    if (ym2 >= yy2) pY2[jj] = ym2; else { pY2[jj] = yy2; st |= 64u; }
                    tb[(size_t)jj] = st;
                }
                for (int ii = 1; ii <= sm; ++ii) {
                    const int i = i0 + ii;
                    const float wai = wa[i - 1], gia = giA[i - 1];
                    const float* srow = S_sub.data() + (size_t)(ii - 1) * sn;
                    const size_t roff = (size_t)ii * (sn + 1);
                    // Col j0 vertical step
                    {
                        float xo1, xe1, xo2, xe2;
                        x_costs(i, j0, xo1, xe1, xo2, xe2);
                        cM[0] = NI; cY1[0] = cY2[0] = NI;
                        uint8_t st = 0;
                        float xm1 = pM[0] + xo1, xx1 = pX1[0] + xe1;
                        if (xm1 >= xx1) cX1[0] = xm1; else { cX1[0] = xx1; st |= 8u; }
                        float xm2 = pM[0] + xo2, xx2 = pX2[0] + xe2;
                        if (xm2 >= xx2) cX2[0] = xm2; else { cX2[0] = xx2; st |= 16u; }
                        tb[roff] = st;
                    }
                    for (int jj = 1; jj <= sn; ++jj) {
                        const int j = j0 + jj;
                        const float wbj = wb[j - 1], gib = giB[j - 1];
                        const float wm = wai * wbj;
                        const float match_igap = (gia * wbj + wai * gib) * ge1;
                        float v0 = pM[jj - 1] + wm * lmm; uint8_t st = 0;
                        float v1 = pX1[jj - 1] + wm * gc1; if (v1 > v0) { v0 = v1; st = 1; }
                        float v2 = pX2[jj - 1] + wm * gc2; if (v2 > v0) { v0 = v2; st = 2; }
                        float v3 = pY1[jj - 1] + wm * gc1; if (v3 > v0) { v0 = v3; st = 3; }
                        float v4 = pY2[jj - 1] + wm * gc2; if (v4 > v0) { v0 = v4; st = 4; }
                        cM[jj] = v0 + wm * srow[jj - 1] + match_igap;

                        float xo1, xe1, xo2, xe2;
                        x_costs(i, j, xo1, xe1, xo2, xe2);
                        float xm1 = pM[jj] + xo1, xx1 = pX1[jj] + xe1;
                        if (xm1 >= xx1) cX1[jj] = xm1; else { cX1[jj] = xx1; st |= 8u; }
                        float xm2 = pM[jj] + xo2, xx2 = pX2[jj] + xe2;
                        if (xm2 >= xx2) cX2[jj] = xm2; else { cX2[jj] = xx2; st |= 16u; }

                        float yo1, ye1, yo2, ye2;
                        y_costs(i, j, yo1, ye1, yo2, ye2);
                        float ym1 = cM[jj - 1] + yo1, yy1 = cY1[jj - 1] + ye1;
                        if (ym1 >= yy1) cY1[jj] = ym1; else { cY1[jj] = yy1; st |= 32u; }
                        float ym2 = cM[jj - 1] + yo2, yy2 = cY2[jj - 1] + ye2;
                        if (ym2 >= yy2) cY2[jj] = ym2; else { cY2[jj] = yy2; st |= 64u; }
                        tb[roff + jj] = st;
                    }
                    std::swap(pM, cM); std::swap(pX1, cX1); std::swap(pX2, cX2); std::swap(pY1, cY1); std::swap(pY2, cY2);
                }
                int st = st_out;
                if (st < 0) {
                    const float vals[5] = {pM[sn], pX1[sn], pX2[sn], pY1[sn], pY2[sn]};
                    st = 0; float best = vals[0];
                    for (int s = 1; s < 5; ++s) if (vals[s] > best) { best = vals[s]; st = s; }
                }
                int ii = sm, jj = sn;
                while (ii > 0 || jj > 0) {
                    const uint8_t code = tb[(size_t)ii * (sn + 1) + jj];
                    if (st == 0) {
                        if (ii <= 0 || jj <= 0) break;
                        mate[i0 + ii - 1] = j0 + jj - 1;
                        st = (int)(code & 7u); --ii; --jj;
                    } else if (st == 1) {
                        if (ii <= 0) break;
                        st = (code & 8u) ? 1 : 0; --ii;
                    } else if (st == 2) {
                        if (ii <= 0) break;
                        st = (code & 16u) ? 2 : 0; --ii;
                    } else if (st == 3) {
                        if (jj <= 0) break;
                        st = (code & 32u) ? 3 : 0; --jj;
                    } else {
                        if (jj <= 0) break;
                        st = (code & 64u) ? 4 : 0; --jj;
                    }
                }
            };

            // Recursive Myers-Miller divide-and-conquer (O(n) working RAM; base case <= 4M cells!)
            std::function<void(int, int, int, int, int, int)> solve_rec = [&](int i0, int i1, int j0, int j1, int st_in, int st_out) {
                const int sm = i1 - i0, sn = j1 - j0;
                if (sm <= 0 || sn <= 0) return;
                if (sm <= 2 || (size_t)sm * (size_t)sn <= 4000000ULL) {
                    solve_dense_sub(i0, i1, j0, j1, st_in, st_out);
                    return;
                }
                const int i_mid = i0 + sm / 2;

                // Forward pass: i0 -> i_mid (including horizontal Y sweep on row i_mid)
                std::vector<float> FM(sn + 1, NI), FX1(sn + 1, NI), FX2(sn + 1, NI), FY1(sn + 1, NI), FY2(sn + 1, NI);
                std::vector<float> cM(sn + 1, NI), cX1(sn + 1, NI), cX2(sn + 1, NI), cY1(sn + 1, NI), cY2(sn + 1, NI);
                if (st_in == 0) FM[0] = 0.0f;
                else if (st_in == 1) FX1[0] = 0.0f;
                else if (st_in == 2) FX2[0] = 0.0f;
                else if (st_in == 3) FY1[0] = 0.0f;
                else FY2[0] = 0.0f;
                for (int jj = 1; jj <= sn; ++jj) {
                    float yo1, ye1, yo2, ye2; y_costs(i0, j0 + jj, yo1, ye1, yo2, ye2);
                    FY1[jj] = std::max(FM[jj - 1] + yo1, FY1[jj - 1] + ye1);
                    FY2[jj] = std::max(FM[jj - 1] + yo2, FY2[jj - 1] + ye2);
                }
                for (int r0 = i0; r0 < i_mid; r0 += HTILE) {
                    const int rows = std::min(HTILE, i_mid - r0);
                    fill_score_tile(r0, rows, j0, sn, st_buf, tmp_buf);
                    for (int r = 0; r < rows; ++r) {
                        const int i = r0 + r + 1;
                        const float wai = wa[i - 1], gia = giA[i - 1];
                        const float* srow = st_buf.data() + (size_t)r * sn;
                        float xo1, xe1, xo2, xe2; x_costs(i, j0, xo1, xe1, xo2, xe2);
                        cM[0] = NI; cY1[0] = cY2[0] = NI;
                        cX1[0] = std::max(FM[0] + xo1, FX1[0] + xe1);
                        cX2[0] = std::max(FM[0] + xo2, FX2[0] + xe2);
                        for (int jj = 1; jj <= sn; ++jj) {
                            const int j = j0 + jj;
                            const float wbj = wb[j - 1], gib = giB[j - 1];
                            const float wm = wai * wbj;
                            const float match_igap = (gia * wbj + wai * gib) * ge1;
                            float v = FM[jj - 1] + wm * lmm;
                            v = std::max(v, FX1[jj - 1] + wm * gc1);
                            v = std::max(v, FX2[jj - 1] + wm * gc2);
                            v = std::max(v, FY1[jj - 1] + wm * gc1);
                            v = std::max(v, FY2[jj - 1] + wm * gc2);
                            cM[jj] = v + wm * srow[jj - 1] + match_igap;

                            x_costs(i, j, xo1, xe1, xo2, xe2);
                            cX1[jj] = std::max(FM[jj] + xo1, FX1[jj] + xe1);
                            cX2[jj] = std::max(FM[jj] + xo2, FX2[jj] + xe2);

                            float yo1, ye1, yo2, ye2; y_costs(i, j, yo1, ye1, yo2, ye2);
                            cY1[jj] = std::max(cM[jj - 1] + yo1, cY1[jj - 1] + ye1);
                            cY2[jj] = std::max(cM[jj - 1] + yo2, cY2[jj - 1] + ye2);
                        }
                        std::swap(FM, cM); std::swap(FX1, cX1); std::swap(FX2, cX2); std::swap(FY1, cY1); std::swap(FY2, cY2);
                    }
                }

                // Reverse pass: i1 -> i_mid + 1 (exact suffix score R[s][jj] starting in state s at (i, j0+jj))
                std::vector<float> RM(sn + 1, NI), RX1(sn + 1, NI), RX2(sn + 1, NI), RY1(sn + 1, NI), RY2(sn + 1, NI);
                std::vector<float> pM(sn + 1, NI), pX1(sn + 1, NI), pX2(sn + 1, NI), pY1(sn + 1, NI), pY2(sn + 1, NI);
                if (st_out < 0) {
                    RM[sn] = RX1[sn] = RX2[sn] = RY1[sn] = RY2[sn] = 0.0f;
                } else {
                    if (st_out == 0) RM[sn] = 0.0f;
                    else if (st_out == 1) RX1[sn] = 0.0f;
                    else if (st_out == 2) RX2[sn] = 0.0f;
                    else if (st_out == 3) RY1[sn] = 0.0f;
                    else RY2[sn] = 0.0f;
                }
                // Row i1 backward horizontal sweep
                for (int jj = sn - 1; jj >= 0; --jj) {
                    float yo1, ye1, yo2, ye2; y_costs(i1, j0 + jj + 1, yo1, ye1, yo2, ye2);
                    RM[jj]  = std::max(RM[jj],  std::max(RY1[jj + 1] + yo1, RY2[jj + 1] + yo2));
                    RY1[jj] = std::max(RY1[jj], RY1[jj + 1] + ye1);
                    RY2[jj] = std::max(RY2[jj], RY2[jj + 1] + ye2);
                }
                // Rows i = i1 - 1 down to i_mid + 1 (leaving RM..RY2 at row i_mid + 1!)
                for (int r_hi = i1; r_hi > i_mid + 1; r_hi -= HTILE) {
                    const int r_lo = std::max(i_mid + 1, r_hi - HTILE);
                    const int rows = r_hi - r_lo;
                    fill_score_tile(r_lo, rows, j0, sn, st_buf, tmp_buf);
                    for (int r = rows - 1; r >= 0; --r) {
                        const int i = r_lo + r; // stepping from row i -> row i + 1 (score row index = i)
                        const float wai = wa[i], gia = giA[i];
                        const float* srow = st_buf.data() + (size_t)r * sn;
                        for (int jj = 0; jj <= sn; ++jj) {
                            const int j = j0 + jj;
                            float xo1, xe1, xo2, xe2; x_costs(i + 1, j, xo1, xe1, xo2, xe2);
                            float bm = std::max(RX1[jj] + xo1, RX2[jj] + xo2);
                            float bx1 = RX1[jj] + xe1;
                            float bx2 = RX2[jj] + xe2;
                            float by1 = NI, by2 = NI;
                            if (jj < sn) {
                                const float wbj = wb[j], gib = giB[j];
                                const float wm = wai * wbj;
                                const float em = RM[jj + 1] + wm * srow[jj] + (gia * wbj + wai * gib) * ge1;
                                bm  = std::max(bm,  em + wm * lmm);
                                bx1 = std::max(bx1, em + wm * gc1);
                                bx2 = std::max(bx2, em + wm * gc2);
                                by1 = std::max(by1, em + wm * gc1);
                                by2 = std::max(by2, em + wm * gc2);
                            }
                            pM[jj] = bm; pX1[jj] = bx1; pX2[jj] = bx2; pY1[jj] = by1; pY2[jj] = by2;
                        }
                        for (int jj = sn - 1; jj >= 0; --jj) {
                            float yo1, ye1, yo2, ye2; y_costs(i, j0 + jj + 1, yo1, ye1, yo2, ye2);
                            pM[jj]  = std::max(pM[jj],  std::max(pY1[jj + 1] + yo1, pY2[jj + 1] + yo2));
                            pY1[jj] = std::max(pY1[jj], pY1[jj + 1] + ye1);
                            pY2[jj] = std::max(pY2[jj], pY2[jj + 1] + ye2);
                        }
                        std::swap(RM, pM); std::swap(RX1, pX1); std::swap(RX2, pX2); std::swap(RY1, pY1); std::swap(RY2, pY2);
                    }
                }

                // Exact crossing across row i_mid -> i_mid + 1:
                // Choose last column j_star on row i_mid, state s_star at (i_mid, j_star), AND the exact
                // single downward step (diagonal -> (i_mid+1, j_star+1, M) OR vertical -> (i_mid+1, j_star, X1/X2))!
                fill_score_tile(i_mid, 1, j0, sn, st_buf, tmp_buf);
                const float* s_mid = st_buf.data();
                const float wai = wa[i_mid], gia = giA[i_mid];
                float best_tot = -1e30f;
                int best_jj = 0, best_s_mid = 0, best_j_next = 0, best_s_next = 1;
                for (int jj = 0; jj <= sn; ++jj) {
                    const int j = j0 + jj;
                    const float Fv[5] = {FM[jj], FX1[jj], FX2[jj], FY1[jj], FY2[jj]};
                    float xo1, xe1, xo2, xe2; x_costs(i_mid + 1, j, xo1, xe1, xo2, xe2);
                    // Vertical X1: from M or X1
                    {
                        float t = Fv[0] + xo1 + RX1[jj];
                        if (t > best_tot) { best_tot = t; best_jj = jj; best_s_mid = 0; best_j_next = jj; best_s_next = 1; }
                        t = Fv[1] + xe1 + RX1[jj];
                        if (t > best_tot) { best_tot = t; best_jj = jj; best_s_mid = 1; best_j_next = jj; best_s_next = 1; }
                    }
                    // Vertical X2: from M or X2
                    {
                        float t = Fv[0] + xo2 + RX2[jj];
                        if (t > best_tot) { best_tot = t; best_jj = jj; best_s_mid = 0; best_j_next = jj; best_s_next = 2; }
                        t = Fv[2] + xe2 + RX2[jj];
                        if (t > best_tot) { best_tot = t; best_jj = jj; best_s_mid = 2; best_j_next = jj; best_s_next = 2; }
                    }
                    // Diagonal M(i_mid + 1, j + 1): from any s in {0..4}
                    if (jj < sn) {
                        const float wbj = wb[j], gib = giB[j];
                        const float wm = wai * wbj;
                        const float em = RM[jj + 1] + wm * s_mid[jj] + (gia * wbj + wai * gib) * ge1;
                        const float tr[5] = {wm * lmm, wm * gc1, wm * gc2, wm * gc1, wm * gc2};
                        for (int s = 0; s < 5; ++s) {
                            float t = Fv[s] + tr[s] + em;
                            if (t > best_tot) { best_tot = t; best_jj = jj; best_s_mid = s; best_j_next = jj + 1; best_s_next = 0; }
                        }
                    }
                }
                if (best_s_next == 0) {
                    mate[i_mid] = j0 + best_jj;
                }
                // Release local DP buffers before recursing so total stack RAM stays O(n)!
                { std::vector<float>().swap(FM); std::vector<float>().swap(FX1); std::vector<float>().swap(FX2); std::vector<float>().swap(FY1); std::vector<float>().swap(FY2); }
                { std::vector<float>().swap(cM); std::vector<float>().swap(cX1); std::vector<float>().swap(cX2); std::vector<float>().swap(cY1); std::vector<float>().swap(cY2); }
                { std::vector<float>().swap(RM); std::vector<float>().swap(RX1); std::vector<float>().swap(RX2); std::vector<float>().swap(RY1); std::vector<float>().swap(RY2); }
                { std::vector<float>().swap(pM); std::vector<float>().swap(pX1); std::vector<float>().swap(pX2); std::vector<float>().swap(pY1); std::vector<float>().swap(pY2); }

                solve_rec(i0, i_mid, j0, j0 + best_jj, st_in, best_s_mid);
                solve_rec(i_mid + 1, i1, j0 + best_j_next, j1, best_s_next, st_out);
            };

            solve_rec(0, m, 0, n, 0, -1);
            return mate_to_map(mate, m, n);
        };

        // Run Step 2 acceptance in original (PA_in, PB_in) orientation for exact dense parity while keeping O(min(m, n)) RAM!
        if (!swapped) {
            return run_ka_acceptance(m, n, H_raw, d_hsp, eval_s, align_gotoh_free_linear, am_out);
        }
        auto eval_s_orig = [&](int i, int j) -> float { return eval_s(j, i); };
        auto align_orig = [&]() -> AlignMap {
            AlignMap lam = align_gotoh_free_linear();
            AlignMap out;
            out.M = lam.M;
            out.a2o = std::move(lam.b2o);
            out.b2o = std::move(lam.a2o);
            return out;
        };
        return run_ka_acceptance(n, m, H_raw, -d_hsp, eval_s_orig, align_orig, am_out);
    };

    auto try_bka_merge = [&](const Profile& PA, const Profile& PB, AlignMap& am_out) -> bool {
        const int m = PA.M, n = PB.M;
        if (m <= 0 || n <= 0) return false;
        if ((size_t)m * (size_t)n > 32000000ULL) return try_bka_merge_linear(PA, PB, am_out);
        std::vector<float> S;
        score_profiles(PA, PB, M_seq, M_3di, inv_pi, w_seq, w_3di, w_emb, w_pssm, S);

        std::vector<float> hsp_p(n + 1, 0.0f), hsp_c(n + 1, 0.0f);
        float H_raw = 0.0f;
        int d_hsp = 0;
        for (int i = 0; i < m; ++i) {
            hsp_c[0] = 0.0f;
            const float* sr = S.data() + (size_t)i * n;
            for (int j = 1; j <= n; ++j) {
                float v = hsp_p[j - 1] + sr[j - 1];
                if (v < 0.0f) v = 0.0f;
                hsp_c[j] = v;
                if (v > H_raw) { H_raw = v; d_hsp = i - (j - 1); }
            }
            std::swap(hsp_p, hsp_c);
        }
        auto eval_s_dense = [&](int i, int j) -> float { return S[(size_t)i * n + j]; };
        auto align_dense = [&]() -> AlignMap { return align_gotoh_free(PA, PB, S, d1, e1, d2, e2); };
        return run_ka_acceptance(m, n, H_raw, d_hsp, eval_s_dense, align_dense, am_out);
    };

    std::vector<std::vector<Block>> active(N + nm);
    std::vector<Block> done_blocks;

    #pragma omp parallel for schedule(dynamic, 8)
    for (int u = 0; u < N; ++u) {
        int L = (int)(off[u + 1] - off[u]);
        Block b;
        b.P = make_leaf_profile(
            L, A, D, aa + off[u],
            q3 ? q3 + (size_t)off[u] * 20 : nullptr,
            z32 ? z32 + (size_t)off[u] * D : nullptr,
            z16 ? z16 + (size_t)off[u] * D : nullptr,
            qp ? qp + (size_t)off[u] * 20 : nullptr,
            pi_seq
        );
        b.hash = fnv1a_seq(aa + off[u], L);
        b.tot_res = L;
        b.seqs = {u};
        std::vector<int> cl(L);
        std::iota(cl.begin(), cl.end(), 0);
        b.scols.push_back(std::move(cl));
        b.sig = block_sig(b.P);
        active[u].push_back(std::move(b));
    }

    for (int l = 1; l <= max_lev; ++l) {
        std::vector<std::vector<Block>> retired(by_lev[l].size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (int q = 0; q < (int)by_lev[l].size(); ++q) {
            int k = by_lev[l][q], x = mg_a[k], y = mg_b[k];
            auto LA = std::move(active[x]);
            auto LB = std::move(active[y]);
            active[x].clear(); active[x].shrink_to_fit();
            active[y].clear(); active[y].shrink_to_fit();

            // Symmetric all-pairs highest-cosine partner matching (100% order-invariant in LA, LB!)
            struct PairCand { float cs; uint64_t hlo, hhi; int ia, jb; };
            std::vector<PairCand> cands;
            cands.reserve(LA.size() * LB.size());
            for (size_t ia = 0; ia < LA.size(); ++ia) {
                for (size_t jb = 0; jb < LB.size(); ++jb) {
                    cands.push_back({
                        cos_blk(LA[ia], LB[jb]),
                        std::min(LA[ia].hash, LB[jb].hash),
                        std::max(LA[ia].hash, LB[jb].hash),
                        (int)ia, (int)jb
                    });
                }
            }
            std::sort(cands.begin(), cands.end(), [](const PairCand& a, const PairCand& b) {
                if (a.cs != b.cs) return a.cs > b.cs;
                if (a.hlo != b.hlo) return a.hlo < b.hlo;
                return a.hhi < b.hhi;
            });

            std::vector<uint8_t> usedA(LA.size(), 0), usedB(LB.size(), 0);
            std::vector<int> triesA(LA.size(), 0), triesB(LB.size(), 0);
            std::vector<Block> outL;
            outL.reserve(LA.size() + LB.size());

            for (const auto& pc : cands) {
                if (usedA[pc.ia] || usedB[pc.jb]) continue;
                if (triesA[pc.ia] >= 3 && triesB[pc.jb] >= 3) continue;
                ++triesA[pc.ia];
                ++triesB[pc.jb];
                AlignMap am;
                // Canonical orientation for identical pair regardless of child swap
                const bool swap_ab = (LA[pc.ia].hash > LB[pc.jb].hash);
                const Block& B1 = swap_ab ? LB[pc.jb] : LA[pc.ia];
                const Block& B2 = swap_ab ? LA[pc.ia] : LB[pc.jb];
                if (try_bka_merge(B1.P, B2.P, am)) {
                    Block mb;
                    mb.P = merge_profiles(B1.P, B2.P, am);
                    mb.hash = std::min(B1.hash, B2.hash);
                    mb.tot_res = B1.tot_res + B2.tot_res;
                    mb.seqs.reserve(B1.seqs.size() + B2.seqs.size());
                    mb.scols.reserve(B1.scols.size() + B2.scols.size());
                    auto& b1m = swap_ab ? LB[pc.jb] : LA[pc.ia];
                    auto& b2m = swap_ab ? LA[pc.ia] : LB[pc.jb];
                    for (size_t s = 0; s < b1m.seqs.size(); ++s) {
                        mb.seqs.push_back(b1m.seqs[s]);
                        auto cc = std::move(b1m.scols[s]);
                        for (int& c : cc) c = am.a2o[c];
                        mb.scols.push_back(std::move(cc));
                    }
                    for (size_t s = 0; s < b2m.seqs.size(); ++s) {
                        mb.seqs.push_back(b2m.seqs[s]);
                        auto cc = std::move(b2m.scols[s]);
                        for (int& c : cc) c = am.b2o[c];
                        mb.scols.push_back(std::move(cc));
                    }
                    mb.sig = block_sig(mb.P);
                    outL.push_back(std::move(mb));
                    usedA[pc.ia] = 1;
                    usedB[pc.jb] = 1;
                }
            }
            for (size_t ia = 0; ia < LA.size(); ++ia) if (!usedA[ia]) outL.push_back(std::move(LA[ia]));
            for (size_t jb = 0; jb < LB.size(); ++jb) if (!usedB[jb]) outL.push_back(std::move(LB[jb]));

            if ((int)outL.size() > MAX_BLK) {
                std::sort(outL.begin(), outL.end(), [](const Block& a, const Block& b) {
                    if (a.tot_res != b.tot_res) return a.tot_res > b.tot_res;
                    return a.hash < b.hash;
                });
                for (size_t z = MAX_BLK; z < outL.size(); ++z) retired[q].push_back(std::move(outL[z]));
                outL.resize(MAX_BLK);
            }
            active[N + k] = std::move(outL);
            std::vector<Block>().swap(LA);
            std::vector<Block>().swap(LB);
        }
        for (auto& rv : retired) {
            for (auto& b : rv) done_blocks.push_back(std::move(b));
        }
    }

    for (auto& b : active[N + nm - 1]) done_blocks.push_back(std::move(b));
    int final_M = 0;
    for (const auto& b : done_blocks) final_M = std::max(final_M, b.P.M);
    for (const auto& b : done_blocks) {
        const int shift = (right_pack && b.P.M < final_M) ? (final_M - b.P.M) : 0;
        for (size_t s = 0; s < b.seqs.size(); ++s) {
            int u = b.seqs[s];
            const auto& cc = b.scols[s];
            int64_t o0 = off[u];
            for (size_t r = 0; r < cc.size(); ++r) out_col[o0 + (int64_t)r] = cc[r] + shift;
        }
    }
    return final_M;
}


// Deterministic C++ O(K log K) length-aware bisect guide tree with exact UPGMA leaves (<= 64).
// Eliminates 150x Python/NumPy per-bucket calls and enables full OpenMP parallelism across buckets!
static void build_bisect_guide_tree_cpp(
    int K, int D_sk, const float* sk_n, const int64_t* lens,
    std::vector<int>& mg_a, std::vector<int>& mg_b
) {
    mg_a.clear(); mg_b.clear();
    if (K <= 1) return;
    mg_a.reserve(K - 1); mg_b.reserve(K - 1);
    int next_node = K;

    auto upgma_leaves = [&](const std::vector<int>& ids) -> int {
        const int m = (int)ids.size();
        if (m == 1) return ids[0];
        std::vector<double> dist((size_t)m * m, 1e30);
        for (int i = 0; i < m; ++i) {
            const float* si = sk_n + (size_t)ids[i] * D_sk;
            for (int j = i + 1; j < m; ++j) {
                const float* sj = sk_n + (size_t)ids[j] * D_sk;
                double dot = 0.0;
                for (int d = 0; d < D_sk; ++d) dot += (double)si[d] * (double)sj[d];
                int64_t li = std::max<int64_t>(1, lens[ids[i]]);
                int64_t lj = std::max<int64_t>(1, lens[ids[j]]);
                double d_len = 1.0 - (double)std::min(li, lj) / (double)std::max(li, lj);
                double d_ij = std::max(0.0, 1.0 - dot) + d_len;
                dist[(size_t)i * m + j] = dist[(size_t)j * m + i] = d_ij;
            }
        }
        std::vector<int> node_id = ids;
        std::vector<double> sz(m, 1.0);
        std::vector<int> active(m);
        std::iota(active.begin(), active.end(), 0);
        while (active.size() > 1) {
            int na = (int)active.size();
            int best_ia = 0, best_ib = 1;
            double best_d = 1e30;
            for (int ia = 0; ia < na; ++ia) {
                int u = active[ia];
                for (int ib = ia + 1; ib < na; ++ib) {
                    double dv = dist[(size_t)u * m + active[ib]];
                    if (dv < best_d) { best_d = dv; best_ia = ia; best_ib = ib; }
                }
            }
            int u = active[best_ia], v = active[best_ib];
            mg_a.push_back(node_id[u]);
            mg_b.push_back(node_id[v]);
            int nid = next_node++;
            double wu = sz[u], wv = sz[v], wt = wu + wv;
            for (int w : active) {
                if (w != u && w != v) {
                    double d_new = (wu * dist[(size_t)u * m + w] + wv * dist[(size_t)v * m + w]) / wt;
                    dist[(size_t)u * m + w] = dist[(size_t)w * m + u] = d_new;
                }
            }
            dist[(size_t)u * m + u] = 1e30;
            node_id[u] = nid;
            sz[u] = wt;
            active.erase(active.begin() + best_ib);
        }
        return node_id[active[0]];
    };

    auto leading_pc = [&](const std::vector<double>& feat, int m, int F_dim, std::vector<double>& proj) {
        std::vector<double> mu(F_dim, 0.0);
        for (int i = 0; i < m; ++i)
            for (int d = 0; d < F_dim; ++d) mu[d] += feat[(size_t)i * F_dim + d];
        for (int d = 0; d < F_dim; ++d) mu[d] /= (double)m;
        std::vector<double> xc((size_t)m * F_dim);
        int i0 = 0; double best_r2 = -1.0;
        for (int i = 0; i < m; ++i) {
            double r2 = 0.0;
            for (int d = 0; d < F_dim; ++d) {
                double v = feat[(size_t)i * F_dim + d] - mu[d];
                xc[(size_t)i * F_dim + d] = v;
                r2 += v * v;
            }
            if (r2 > best_r2) { best_r2 = r2; i0 = i; }
        }
        proj.resize(m);
        if (best_r2 <= 1e-14) {
            for (int i = 0; i < m; ++i) proj[i] = (double)i;
            return;
        }
        std::vector<double> v(F_dim);
        double vn = std::sqrt(best_r2);
        for (int d = 0; d < F_dim; ++d) v[d] = xc[(size_t)i0 * F_dim + d] / vn;
        std::vector<double> u(m), v_nxt(F_dim);
        for (int it = 0; it < 10; ++it) {
            for (int i = 0; i < m; ++i) {
                double s = 0.0;
                const double* row = xc.data() + (size_t)i * F_dim;
                for (int d = 0; d < F_dim; ++d) s += row[d] * v[d];
                u[i] = s;
            }
            std::fill(v_nxt.begin(), v_nxt.end(), 0.0);
            for (int i = 0; i < m; ++i) {
                double ui = u[i];
                const double* row = xc.data() + (size_t)i * F_dim;
                for (int d = 0; d < F_dim; ++d) v_nxt[d] += row[d] * ui;
            }
            double nrm = 0.0;
            for (int d = 0; d < F_dim; ++d) nrm += v_nxt[d] * v_nxt[d];
            nrm = std::sqrt(nrm);
            if (nrm <= 1e-12) break;
            for (int d = 0; d < F_dim; ++d) v[d] = v_nxt[d] / nrm;
        }
        double skew3 = 0.0;
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            const double* row = xc.data() + (size_t)i * F_dim;
            for (int d = 0; d < F_dim; ++d) s += row[d] * v[d];
            proj[i] = s;
            skew3 += s * s * s;
        }
        int sign = 1;
        if (std::fabs(skew3) > 1e-12) {
            if (skew3 < 0.0) sign = -1;
        } else {
            std::vector<double> srt = proj;
            std::sort(srt.begin(), srt.end(), [](double a, double b) {
                double aa = std::fabs(a), ab = std::fabs(b);
                return (std::fabs(aa - ab) > 1e-12) ? (aa > ab) : (a > b);
            });
            for (int k = 0; k < m; ++k) {
                if (k + 1 < m && std::fabs(std::fabs(srt[k]) - std::fabs(srt[k + 1])) <= 1e-12 && srt[k] * srt[k + 1] < 0.0) {
                    ++k;
                    continue;
                }
                if (std::fabs(srt[k]) > 1e-12) { if (srt[k] < 0.0) sign = -1; break; }
            }
        }
        if (sign < 0) for (double& p : proj) p = -p;
    };

    auto build_rec = [&](auto& self, const std::vector<int>& ids) -> int {
        const int m = (int)ids.size();
        if (m == 1) return ids[0];
        if (m <= 64) return upgma_leaves(ids);
        std::vector<double> llog(m);
        double lsum = 0.0, lsum2 = 0.0;
        for (int i = 0; i < m; ++i) {
            double lv = std::log1p((double)lens[ids[i]]);
            llog[i] = lv; lsum += lv; lsum2 += lv * lv;
        }
        double lmu = lsum / m;
        double lsd = std::sqrt(std::max(0.0, lsum2 / m - lmu * lmu));
        const int F_dim = (lsd > 1e-6) ? (D_sk + 1) : D_sk;
        std::vector<double> feat((size_t)m * F_dim);
        for (int i = 0; i < m; ++i) {
            const float* s = sk_n + (size_t)ids[i] * D_sk;
            double* dst = feat.data() + (size_t)i * F_dim;
            for (int d = 0; d < D_sk; ++d) dst[d] = (double)s[d];
            if (lsd > 1e-6) dst[D_sk] = ((llog[i] - lmu) / lsd) * 0.5;
        }
        std::vector<double> proj;
        leading_pc(feat, m, F_dim, proj);
        std::vector<int> ord(m);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return proj[a] < proj[b]; });
        const int mid = m / 2;
        std::vector<int> left_ids(mid), right_ids(m - mid);
        for (int i = 0; i < mid; ++i) left_ids[i] = ids[ord[i]];
        for (int i = mid; i < m; ++i) right_ids[i - mid] = ids[ord[i]];
        std::sort(left_ids.begin(), left_ids.end());
        std::sort(right_ids.begin(), right_ids.end());
        int lr = self(self, left_ids);
        int rr = self(self, right_ids);
        int nid = next_node++;
        mg_a.push_back(lr); mg_b.push_back(rr);
        return nid;
    };

    std::vector<int> root_ids(K);
    std::iota(root_ids.begin(), root_ids.end(), 0);
    build_rec(build_rec, root_ids);
}

// Single zero-Python-loop native driver extracting, guide-tree bisecting, and BKA-packing ALL insert buckets in parallel!
static int bka_pack_all_buckets_impl(
    int N, const int64_t* offsets, const uint8_t* aa_flat,
    const float* q3_flat, const float* z32_flat, const uint16_t* z16_flat, const float* qp_flat,
    int A, int D, const float* pi_seq, const float* M_seq, const float* M_3di,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    float em_d1, float em_e1, float em_d2, float em_e2,
    int M_in, int M_m, int* match_cols, int* out_col
) {
    if (M_m <= 0 || M_in <= 0 || N <= 1) return M_in;

    std::vector<uint8_t> mmask(M_in, 0);
    for (int m = 0; m < M_m; ++m) if (match_cols[m] >= 0 && match_cols[m] < M_in) mmask[match_cols[m]] = 1;
    std::vector<int> col_bkt(M_in, 0);
    {
        int b = 0;
        for (int c = 0; c < M_in; ++c) {
            while (b < M_m && match_cols[b] < c) ++b;
            col_bkt[c] = b;
        }
    }

    const int n_bkt = M_m + 1;
    std::vector<int> bkt_w0(n_bkt, 0);
    bkt_w0[0] = match_cols[0];
    for (int m = 1; m < M_m; ++m) bkt_w0[m] = match_cols[m] - match_cols[m - 1] - 1;
    bkt_w0[M_m] = M_in - match_cols[M_m - 1] - 1;

    static constexpr int MIN_INS_LEN = 4;
    struct Span { int u, r0, r1; };
    std::vector<std::vector<Span>> bkt_spans(n_bkt);
    bool any_bkt = false;
    for (int b = 0; b < n_bkt; ++b) if (bkt_w0[b] >= MIN_INS_LEN) any_bkt = true;
    if (!any_bkt) return M_in;

    // Extract all insert spans across N sequences in one O(sum L) C++ scan!
    for (int u = 0; u < N; ++u) {
        int64_t o0 = offsets[u], o1 = offsets[u + 1];
        int L = (int)(o1 - o0);
        if (L <= 0) continue;
        const int* cs = out_col + o0;
        int r = 0;
        while (r < L) {
            int c = cs[r];
            if (mmask[c]) { ++r; continue; }
            int b = col_bkt[c];
            int r_start = r;
            ++r;
            while (r < L && !mmask[cs[r]] && col_bkt[cs[r]] == b) ++r;
            if (bkt_w0[b] >= MIN_INS_LEN) {
                bkt_spans[b].push_back({u, r_start, r});
            }
        }
    }

    std::vector<int> active_bkts;
    for (int b = 0; b < n_bkt; ++b) {
        if (bkt_w0[b] < MIN_INS_LEN) continue;
        int n_long = 0;
        for (const auto& sp : bkt_spans[b]) if (sp.r1 - sp.r0 >= MIN_INS_LEN) ++n_long;
        if (n_long >= 2) active_bkts.push_back(b);
    }
    if (active_bkts.empty()) return M_in;

    struct BktOut {
        int new_w = 0;
        std::vector<Span> long_sp, stub_sp;
        std::vector<int64_t> b_off;
        std::vector<int> oc_b;
        int shift_long = 0;
        bool valid = false;
    };
    std::vector<BktOut> results(n_bkt);

    // Parallelize across buckets (with nested OpenMP inside large buckets automatically serialized or shared cleanly)!
    const bool use_emb_sk = ((z32_flat != nullptr || z16_flat != nullptr) && D > 0);
    const int D_sk = use_emb_sk ? D : A;

    std::vector<int> small_bkts, large_bkts;
    for (int b : active_bkts) {
        int kb = 0;
        for (const auto& sp : bkt_spans[b]) if (sp.r1 - sp.r0 >= MIN_INS_LEN) ++kb;
        if (kb >= 32) large_bkts.push_back(b);
        else small_bkts.push_back(b);
    }

    auto process_one_bucket = [&](int b) {
        BktOut& bo = results[b];
        for (const auto& sp : bkt_spans[b]) {
            if (sp.r1 - sp.r0 >= MIN_INS_LEN) bo.long_sp.push_back(sp);
            else bo.stub_sp.push_back(sp);
        }
        const int K_b = (int)bo.long_sp.size();
        if (K_b < 2) return;

        bo.b_off.assign(K_b + 1, 0);
        std::vector<int64_t> b_lens(K_b);
        for (int i = 0; i < K_b; ++i) {
            b_lens[i] = bo.long_sp[i].r1 - bo.long_sp[i].r0;
            bo.b_off[i + 1] = bo.b_off[i] + b_lens[i];
        }
        const int64_t tot_b = bo.b_off[K_b];
        std::vector<uint8_t> b_aa(tot_b);
        std::vector<float> b_q3(q3_flat ? (size_t)tot_b * 20 : 0);
        std::vector<float> b_qp(qp_flat ? (size_t)tot_b * 20 : 0);
        std::vector<float> b_z32(z32_flat ? (size_t)tot_b * D : 0);
        std::vector<uint16_t> b_z16((!z32_flat && z16_flat) ? (size_t)tot_b * D : 0);
        std::vector<float> b_sk((size_t)K_b * D_sk, 0.0f);

        for (int bi = 0; bi < K_b; ++bi) {
            const int64_t g0 = offsets[bo.long_sp[bi].u] + bo.long_sp[bi].r0;
            const int len_i = (int)b_lens[bi];
            const int64_t d0 = bo.b_off[bi];
            std::memcpy(b_aa.data() + d0, aa_flat + g0, (size_t)len_i);
            if (q3_flat) std::memcpy(b_q3.data() + (size_t)d0 * 20, q3_flat + (size_t)g0 * 20, (size_t)len_i * 20 * sizeof(float));
            if (qp_flat) std::memcpy(b_qp.data() + (size_t)d0 * 20, qp_flat + (size_t)g0 * 20, (size_t)len_i * 20 * sizeof(float));
            float* sk_row = b_sk.data() + (size_t)bi * D_sk;
            if (z32_flat) {
                std::memcpy(b_z32.data() + (size_t)d0 * D, z32_flat + (size_t)g0 * D, (size_t)len_i * D * sizeof(float));
                for (int r = 0; r < len_i; ++r) {
                    const float* zr = z32_flat + (size_t)(g0 + r) * D;
                    for (int d = 0; d < D; ++d) sk_row[d] += zr[d];
                }
            } else if (z16_flat) {
                std::memcpy(b_z16.data() + (size_t)d0 * D, z16_flat + (size_t)g0 * D, (size_t)len_i * D * sizeof(uint16_t));
                for (int r = 0; r < len_i; ++r) {
                    const uint16_t* zr = z16_flat + (size_t)(g0 + r) * D;
                    for (int d = 0; d < D; ++d) sk_row[d] += msa_fp16_to_fp32(zr[d]);
                }
            } else {
                for (int r = 0; r < len_i; ++r) {
                    uint8_t a = aa_flat[g0 + r];
                    if (a < A) sk_row[a] += 1.0f;
                }
            }
            double n2 = 0.0;
            for (int d = 0; d < D_sk; ++d) n2 += (double)sk_row[d] * (double)sk_row[d];
            if (n2 > 1e-16) {
                float inv = (float)(1.0 / std::sqrt(n2));
                for (int d = 0; d < D_sk; ++d) sk_row[d] *= inv;
            }
        }

        std::vector<int> mg_a, mg_b;
        build_bisect_guide_tree_cpp(K_b, D_sk, b_sk.data(), b_lens.data(), mg_a, mg_b);
        bo.oc_b.resize(tot_b);
        int M_b = bka_bucket_align_impl(
            K_b, bo.b_off.data(), b_aa.data(),
            q3_flat ? b_q3.data() : nullptr,
            z32_flat ? b_z32.data() : nullptr,
            (!z32_flat && z16_flat) ? b_z16.data() : nullptr,
            qp_flat ? b_qp.data() : nullptr,
            A, D, pi_seq, M_seq, M_3di,
            mg_a.data(), mg_b.data(),
            w_seq, w_3di, w_emb, w_pssm,
            em_d1, em_e1, em_d2, em_e2,
            (b == 0) ? 1 : 0, bo.oc_b.data()
        );
        if (M_b < 0) return;
        int max_stub = 0;
        for (const auto& sp : bo.stub_sp) max_stub = std::max(max_stub, sp.r1 - sp.r0);
        int W_b = std::max(M_b, max_stub);
        bo.new_w = W_b;
        bo.shift_long = (b == 0 && W_b > M_b) ? (W_b - M_b) : 0;
        bo.valid = true;
    };

    #pragma omp parallel for schedule(dynamic, 1) if (small_bkts.size() > 1)
    for (int idx = 0; idx < (int)small_bkts.size(); ++idx) process_one_bucket(small_bkts[idx]);
    for (int b : large_bkts) process_one_bucket(b);

    std::vector<int> bkt_new_w = bkt_w0;
    for (int b : active_bkts) if (results[b].valid) bkt_new_w[b] = results[b].new_w;

    std::vector<int> bkt_off(n_bkt, 0), match_new(M_m, 0);
    int cur = 0;
    for (int m = 0; m < M_m; ++m) {
        bkt_off[m] = cur;
        cur += bkt_new_w[m];
        match_new[m] = cur;
        ++cur;
    }
    bkt_off[M_m] = cur;
    cur += bkt_new_w[M_m];
    const int M_new = cur;

    std::vector<int> old2new(M_in, 0);
    int c_old = 0;
    for (int m = 0; m < M_m; ++m) {
        int w0 = bkt_w0[m];
        if (!results[m].valid && w0 > 0) {
            for (int k = 0; k < w0; ++k) old2new[c_old + k] = bkt_off[m] + k;
        }
        c_old += w0;
        old2new[c_old++] = match_new[m];
    }
    {
        int w0 = bkt_w0[M_m];
        if (!results[M_m].valid && w0 > 0) {
            for (int k = 0; k < w0; ++k) old2new[c_old + k] = bkt_off[M_m] + k;
        }
    }

    const int64_t tot_res = offsets[N];
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < tot_res; ++i) out_col[i] = old2new[out_col[i]];

    for (int b : active_bkts) {
        const BktOut& bo = results[b];
        if (!bo.valid) continue;
        const int off_b = bkt_off[b];
        const int sh = bo.shift_long;
        for (size_t bi = 0; bi < bo.long_sp.size(); ++bi) {
            const auto& sp = bo.long_sp[bi];
            int64_t base_u = offsets[sp.u] + sp.r0;
            int64_t d0 = bo.b_off[bi];
            int len_i = sp.r1 - sp.r0;
            for (int r = 0; r < len_i; ++r) out_col[base_u + r] = off_b + bo.oc_b[d0 + r] + sh;
        }
        const int W_b = bo.new_w;
        for (const auto& sp : bo.stub_sp) {
            int64_t base_u = offsets[sp.u] + sp.r0;
            int L_s = sp.r1 - sp.r0;
            int c0 = (b == 0) ? (off_b + W_b - L_s) : off_b;
            for (int r = 0; r < L_s; ++r) out_col[base_u + r] = c0 + r;
        }
    }

    for (int m = 0; m < M_m; ++m) match_cols[m] = match_new[m];
    return M_new;
}

} // namespace plan7
} // namespace cladon
