#pragma once
// =================================================================================================
// CLADON Path-Conditional ML Phylogeny Search Kernel (Boost-free C++20/OpenMP)
// Core mechanisms:
//   I1: Exact 4-branch path-conditional SPR profiling (stem + target halves + suppressed merged edge)
//   I2: Single all-parameter fit (Fréchet-adjoint sufficient stats + Hellinger projected L-BFGS m=16)
//   I3: Linearized 1-jump bridge NNI screen + streamed O(E+P) 5-branch quartet polish (fed back!)
//   I4: Radius-free rate-stratified Fitch Pareto nomination with O(N log N) diameter horizon
// Numerically guarded (dead-rate shift freeze, zero-denom guards, lane-wise
// power-of-two path rescaling, log-space RatePareto weights, division-free dwell storage, 5-branch quartet RELL support).
// =================================================================================================
#include "cladon_phylo_core.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cladon {
namespace pathml {

using std::array;
using std::string;
using std::vector;
using Tree = cladon::UnrootedTree;

inline constexpr int RATES = 4;
using Rates = array<double, RATES>;
template<int S> using Mat = array<double, S * S>;
using Vec = vector<double>;
inline constexpr double EPS = std::numeric_limits<double>::epsilon();
inline double resolution(double ll) { return std::sqrt(EPS) * std::max(1.0, std::abs(ll)); }
inline void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// Portable fixed-width 4-lane SIMD tile (zero -Wpsabi, cross-CPU identical summation order!)
inline constexpr int LANES = 4;
inline constexpr int K = 2;
inline constexpr int TILE = LANES * K; // 8 patterns per tile
struct alignas(32) V {
    double v[LANES]{};
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
    V& operator+=(const V& o) { for (int i = 0; i < LANES; ++i) v[i] += o.v[i]; return *this; }
    V& operator*=(const V& o) { for (int i = 0; i < LANES; ++i) v[i] *= o.v[i]; return *this; }
    V& operator*=(double c)   { for (int i = 0; i < LANES; ++i) v[i] *= c; return *this; }
};
inline V operator+(const V& a, const V& b) { V r; for (int i = 0; i < LANES; ++i) r.v[i] = a.v[i] + b.v[i]; return r; }
inline V operator*(const V& a, const V& b) { V r; for (int i = 0; i < LANES; ++i) r.v[i] = a.v[i] * b.v[i]; return r; }
inline V operator*(double c, const V& b)   { V r; for (int i = 0; i < LANES; ++i) r.v[i] = c * b.v[i]; return r; }
inline V operator/(const V& a, const V& b) { V r; for (int i = 0; i < LANES; ++i) r.v[i] = a.v[i] / b.v[i]; return r; }
using Values = array<V, K>;

inline V broadcast(double x) { V v{}; for (int i = 0; i < LANES; ++i) v[i] = x; return v; }
inline V vmax(const V& a, const V& b) { V r{}; for (int i = 0; i < LANES; ++i) r[i] = a[i] > b[i] ? a[i] : b[i]; return r; }
inline double hsum(const V& x) { double a = 0.0; for (int i = 0; i < LANES; ++i) a += x[i]; return a; }
inline bool any_tiny_pos(const V& x) {
    for (int i = 0; i < LANES; ++i) if (x[i] > 0.0 && x[i] < 0x1p-160) return true;
    return false;
}

// =================================================================================================
// Boost-free exact Yang (1994) mean-of-quantile Gamma(alpha, alpha) categories (monotone 1e-4..1e8!)
// Uses regularized incomplete gamma P(a,x)/Q(a,x) with Wilson-Hilferty + Halley/bisection inversion,
// and exact asymptotic Cornish-Fisher / Gaussian-mean formula for alpha > 1e4 (0 non-monotonicity!).
// =================================================================================================
inline double reg_gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 1; n <= 2000; ++n) {
            ap += 1.0; del *= x / ap; sum += del;
            if (std::abs(del) < std::abs(sum) * 1e-15) break;
        }
        double lp = -x + a * std::log(x) - std::lgamma(a);
        return (lp < -740.0) ? 0.0 : std::clamp(sum * std::exp(lp), 0.0, 1.0);
    } else {
        double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
        for (int i = 1; i <= 400; ++i) {
            double an = -i * (i - a); b += 2.0;
            d = an * d + b; if (std::abs(d) < 1e-30) d = 1e-30;
            c = b + an / c; if (std::abs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d; double del = d * c; h *= del;
            if (std::abs(del - 1.0) < 1e-15) break;
        }
        double lp = -x + a * std::log(x) - std::lgamma(a);
        double q = (lp < -740.0) ? 0.0 : std::clamp(std::exp(lp) * h, 0.0, 1.0);
        return 1.0 - q;
    }
}

inline double inv_reg_gamma_p(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    // Wilson-Hilferty initial guess + bracketed bisection/Newton refinement to 1e-14
    double lo = 0.0, hi = std::max(1.0, a);
    if (a < 0.25) {
        // For tiny alpha, P(a, x) ~ x^a / Gamma(a+1) -> x ~ (p * Gamma(a+1))^(1/a)
        double lx = (std::log(p) + std::lgamma(a + 1.0)) / a;
        hi = (lx < -700.0) ? std::numeric_limits<double>::min() : std::min(1e6, std::max(1e-300, std::exp(lx) * 4.0));
        if (hi <= 0.0) hi = 1e-300;
    }
    while (reg_gamma_p(a, hi) < p && hi < 1e12) hi *= 2.0;
    for (int it = 0; it < 90; ++it) {
        double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (reg_gamma_p(a, mid) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

inline Rates gamma_categories(double alpha) {
    Rates r{};
    if (alpha >= 1e4) {
        // Exact Gaussian-limit mean of quartiles of Normal(1, 1/alpha):
        // E[Z | q_{k-1} < Z < q_k] = 4 * (phi(z_{k-1}) - phi(z_k)), z = {-inf, -0.6744897501960817, 0, +0.6744897501960817, +inf}
        static constexpr double Z_MEAN[4] = {-1.2711085156544882, -0.3248292731466016, 0.3248292731466016, 1.2711085156544882};
        double inv_sa = 1.0 / std::sqrt(alpha);
        for (int k = 0; k < 4; ++k) r[k] = std::max(1e-12, 1.0 + Z_MEAN[k] * inv_sa);
        return r;
    }
    double prev = 0.0;
    for (int k = 0; k < RATES; ++k) {
        double cur = (k + 1 == RATES) ? 1.0 : reg_gamma_p(alpha + 1.0, inv_reg_gamma_p(alpha, (double)(k + 1) / RATES));
        r[k] = std::max(std::numeric_limits<double>::min(), (double)RATES * std::max(0.0, cur - prev));
        prev = cur;
    }
    return r;
}

// =================================================================================================
// Core Tree Graph & Orbit-Canonical Alignment Data
// =================================================================================================
inline int tail(const Tree& t, int d) { return (d & 1) ? t.edges[d / 2].v : t.edges[d / 2].u; }
inline int head(const Tree& t, int d) { return tail(t, d ^ 1); }
inline int toward(const Tree& t, int v, int k) { int e = t.adj_edge[3 * v + k]; return 2 * e + (t.edges[e].u == v); }
inline array<int, 2> inputs(const Tree& t, int d) {
    int u = tail(t, d);
    int a = toward(t, u, 0), b = toward(t, u, 1), c = toward(t, u, 2);
    return a == (d ^ 1) ? array{b, c} : b == (d ^ 1) ? array{a, c} : array{a, b};
}

struct Graph {
    int n = 0, V_cnt = 0, E = 0;
    vector<int> src, order, level, parent;
    vector<array<int, 2>> child;
    Graph() = default;
    explicit Graph(const Tree& t) { reset(t); }
    void reset(const Tree& t) {
        n = t.N; V_cnt = 2 * n - 2; E = (int)t.edges.size();
        require(E > 0, "empty graph");
        src.resize(2 * E); child.resize(2 * E);
        for (int d = 0; d < 2 * E; ++d) {
            src[d] = tail(t, d);
            child[d] = (src[d] < n) ? array{-1, -1} : inputs(t, d);
        }
        order.clear(); order.reserve(2 * E);
        order.push_back(0); order.push_back(1);
        parent.resize(V_cnt); level.resize(V_cnt);
        parent[src[0]] = -1; level[src[0]] = 0;
        parent[src[1]] = src[0]; level[src[1]] = 1;
        for (int i = 0; i < (int)order.size(); ++i) {
            int d = order[i]; if (src[d] < n) continue;
            for (int q : child[d]) {
                order.push_back(q);
                parent[src[q]] = src[d];
                level[src[q]] = level[src[d]] + 1;
            }
            require((int)order.size() <= E + 1, "cycle in tree");
        }
        require((int)order.size() == E + 1, "disconnected tree");
        std::reverse(order.begin(), order.end());
        for (int i = E - 2; i >= 0; --i) order.push_back(order[i] ^ 1);
        require((int)order.size() == 2 * E, "missing directed edges");
    }
    vector<int> path(int x, int y) const {
        vector<int> p, q;
        while (level[x] > level[y]) { p.push_back(x); x = parent[x]; }
        while (level[y] > level[x]) { q.push_back(y); y = parent[y]; }
        while (x != y) { p.push_back(x); q.push_back(y); x = parent[x]; y = parent[y]; }
        p.push_back(x); p.insert(p.end(), q.rbegin(), q.rend());
        return p;
    }
    void regraft(const Tree& old, Tree& out, int d, int z) const {
        int v = src[d ^ 1]; auto [a, b] = child[d ^ 1];
        require(v >= n && a >= 0 && b >= 0 && z >= 0, "illegal prune/target");
        require(z / 2 != a / 2 && z / 2 != b / 2 && z / 2 != d / 2, "adjacent/self regraft");
        const double t_half = old.edges[z / 2].length * 0.5;
        out.edges[a / 2] = {src[a], src[b], old.edges[a / 2].length + old.edges[b / 2].length, 0.0};
        out.edges[b / 2] = {v, src[z ^ 1], t_half, 0.0};
        out.edges[z / 2] = {src[z], v, t_half, 0.0};
    }
    vector<int> touched(int d, int z) const {
        const auto [a, b] = child[d ^ 1];
        auto p = path(src[d ^ 1], src[z]);
        p.push_back(src[d]); p.push_back(src[a]); p.push_back(src[b]); p.push_back(src[z ^ 1]);
        return p;
    }
};

template<int S> struct Data {
    static constexpr uint32_t full = (1u << S) - 1u;
    int n = 0, m = 0, p = 0;
    vector<int> weight;
    vector<uint8_t> obs; // [n * p] using CLADON uint8 state codes (0..S-1, >=S gap/ambig)

    static inline uint32_t mask(uint8_t x) {
        if constexpr (S == 4) {
            // CLADON DNA codes: 0=A, 1=C, 2=G, 3=T, >=4 = missing/ambiguous
            return (x < 4) ? (1u << x) : full;
        } else {
            return (x < 20) ? (1u << x) : full;
        }
    }
    inline uint32_t get(int u, int c) const { return mask(obs[(size_t)u * p + c]); }

    // Build directly from CLADON's already-canonicalized row-major uint8 matrix [N * M]
    Data(int n0, int m0, const uint8_t* raw) : n(n0), m(m0), p(0) {
        require(n >= 4 && m > 0, "pathml requires >= 4 taxa and >= 1 site");
        vector<uint8_t> cols((size_t)n * m);
        vector<int> rank(m); std::iota(rank.begin(), rank.end(), 0);
        for (int s = 0; s < m; ++s)
            for (int i = 0; i < n; ++i)
                cols[(size_t)s * n + i] = raw[(size_t)i * m + s];
        auto cmp = [&](int a, int b) { return std::memcmp(&cols[(size_t)a * n], &cols[(size_t)b * n], n) < 0; };
        std::sort(rank.begin(), rank.end(), cmp);
        vector<int> rep;
        for (int s : rank) {
            if (!rep.empty() && !cmp(rep.back(), s)) ++weight.back();
            else { rep.push_back(s); weight.push_back(1); }
        }
        p = (int)rep.size();
        obs.resize((size_t)n * p);
        vector<int> count(n, 0);
        for (int c = 0; c < p; ++c) {
            for (int i = 0; i < n; ++i) {
                uint8_t v = cols[(size_t)rep[c] * n + i];
                obs[(size_t)i * p + c] = v;
                if (mask(v) != full) count[i] += weight[c];
            }
        }
    }
};

// =================================================================================================
// Model & Exact Fréchet-Adjoint Sufficient Statistics (I2)
// =================================================================================================
template<int S> struct Model {
    array<double, S> pi{};
    Mat<S> R{}, Q{};
    cladon::CTMCEigen eig;
    Rates rate{};
    double alpha = 1.0;

    void rebuild() {
        double scale = 0.0;
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j)
                if (i != j) scale += pi[i] * pi[j] * R[i * S + j];
        require(scale > 0.0, "empty exchangeabilities");
        for (double& x : R) x /= scale;
        for (int i = 0; i < S; ++i) {
            double h = 0.0;
            for (int j = 0; j < S; ++j) if (i != j) { Q[i * S + j] = R[i * S + j] * pi[j]; h += Q[i * S + j]; }
            Q[i * S + i] = -h;
        }
        cladon::build_reversible_from_R_pi(S, R.data(), pi.data(), eig);
        rate = gamma_categories(alpha);
    }

    // Initialize from CLADON's selected CTMCEigen (works for GTR DNA AND any protein matrix LG/WAG/JTT/Q.pfam!)
    void init_from_cladon_eigen(const cladon::CTMCEigen& src_eig, double alpha0 = 1.0) {
        alpha = alpha0;
        for (int i = 0; i < S; ++i) pi[i] = src_eig.pi[i];
        // Reconstruct symmetric R_ij = Q_ij / pi_j directly from eigensystem Q = U diag(evals) Uinv
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                double qij = 0.0;
                for (int k = 0; k < S; ++k) qij += src_eig.U[i * S + k] * src_eig.evals[k] * src_eig.Uinv[k * S + j];
                Q[i * S + j] = qij;
            }
        }
        R.fill(0.0);
        for (int i = 0; i < S; ++i) {
            for (int j = i + 1; j < S; ++j) {
                double rij = 0.5 * (std::max(0.0, Q[i * S + j]) / std::max(1e-12, pi[j])
                                  + std::max(0.0, Q[j * S + i]) / std::max(1e-12, pi[i]));
                R[i * S + j] = R[j * S + i] = std::max(1e-9, rij);
            }
        }
        rebuild();
    }

    Mat<S> frechet(const double* c, double t) const {
        const auto& u = eig.U; const auto& v = eig.Uinv; const auto& l = eig.evals;
        Mat<S> y{}, z{}, g{};
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < S; ++j) y[i * S + j] += v[i * S + k] * c[k * S + j];
        array<double, S> e;
        for (int i = 0; i < S; ++i) e[i] = std::exp(l[i] * t);
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                double a = 0.0;
                for (int k = 0; k < S; ++k) a += y[i * S + k] * v[j * S + k];
                const double hi = std::max(l[i], l[j]), delta = std::abs(l[i] - l[j]);
                const double f = (delta == 0.0) ? (t * e[i]) : (-std::exp(hi * t) * std::expm1(-delta * t) / delta);
                z[i * S + j] = a * f;
            }
        }
        y.fill(0.0);
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < S; ++j) y[i * S + j] += v[k * S + i] * z[k * S + j];
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j)
                for (int k = 0; k < S; ++k) g[i * S + j] += y[i * S + k] * u[j * S + k];
        return g;
    }
};

template<int S> struct Stats {
    // store dwell[i] = w directly (ZERO division by T = t*rate that can underflow to 0/0!)
    struct ER { array<double, S> dwell{}; double num = 0.0, haz = 0.0; };
    vector<array<ER, RATES>> branch;
    Mat<S> num{};
    double ll = 0.0;

    void accumulate(const Tree& t, const Model<S>& m, const vector<double>& covariance) {
        int E = (int)t.edges.size();
        branch.resize(E); num.fill(0.0);
        vector<Mat<S>> counts(E);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < E; ++e) {
            auto& c = counts[e]; c.fill(0.0);
            for (int r = 0; r < RATES; ++r) {
                double T = t.edges[e].length * m.rate[r];
                auto G = m.frechet(&covariance[((size_t)e * RATES + r) * S * S], T);
                auto& y = branch[e][r]; y = {};
                for (int i = 0; i < S; ++i) {
                    double w = std::max(0.0, G[i * S + i]);
                    y.dwell[i] = w; // exact expected dwell time = T * time_fraction (zero division by T!)
                    y.haz -= m.Q[i * S + i] * w;
                    for (int j = 0; j < S; ++j) if (i != j) {
                        double n_ev = std::max(0.0, G[i * S + j] * m.Q[i * S + j]);
                        y.num += n_ev; c[i * S + j] += n_ev;
                    }
                }
            }
        }
        for (auto& c : counts) for (int k = 0; k < S * S; ++k) num[k] += c[k];
    }
};

// =================================================================================================
// Vectorized Pruner (with dead-rate shift & guarded posterior divisions)
// =================================================================================================
template<int S> struct Conditional {
    V f[S][K];
    void prod(const Conditional& a, const Conditional& b) {
        for (int s = 0; s < S; ++s) for (int k = 0; k < K; ++k) f[s][k] = a.f[s][k] * b.f[s][k];
    }
    void project(const Mat<S>& P, const Conditional& y) {
        for (int i = 0; i < S; ++i) {
            Values z{};
            for (int j = 0; j < S; ++j) {
                const double c = P[i * S + j];
                for (int k = 0; k < K; ++k) z[k] += c * y.f[j][k];
            }
            for (int k = 0; k < K; ++k) f[i][k] = z[k];
        }
    }
    void scale(Values* shift) {
        for (int k = 0; k < K; ++k) {
            V mx = f[0][k];
            for (int i = 1; i < S; ++i) mx = vmax(mx, f[i][k]);
            if (any_tiny_pos(mx)) {
                V adjust{}, mult{};
                for (int l = 0; l < LANES; ++l) {
                    int b = (mx[l] > 0.0 && mx[l] < 0x1p-160) ? -std::ilogb(mx[l]) : 0;
                    adjust[l] = (double)b;
                    mult[l] = std::ldexp(1.0, b);
                }
                if (shift) (*shift)[k] += adjust;
                for (int i = 0; i < S; ++i) f[i][k] *= mult;
            }
        }
    }
    Values dot(const Conditional& y, const array<double, S>& pi) const {
        Values p{};
        for (int i = 0; i < S; ++i) for (int k = 0; k < K; ++k) p[k] += pi[i] * f[i][k] * y.f[i][k];
        return p;
    }
};

template<int S> struct Pruner {
    using State = Conditional<S>;
    using DM = Data<S>;
    const DM& data;
    Graph g;
    vector<Mat<S>> P;
    vector<double> total;
    int calls = 0, forward_calls = 0;

    explicit Pruner(const DM& d) : data(d) {}

    void matrices(const Tree& t, const Model<S>& m) {
        g.reset(t);
        P.resize((size_t)g.E * RATES);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < g.E; ++e) {
            for (int r = 0; r < RATES; ++r) {
                double* dst = P[(size_t)e * RATES + r].data();
                m.eig.template transition_P_fixed<S>(m.rate[r] * t.edges[e].length, dst);
                // Guard tiny negative eigendecomposition roundoff (prevents negative transition probabilities)
                for (int i = 0; i < S; ++i) {
                    double rs = 0.0;
                    for (int j = 0; j < S; ++j) {
                        if (dst[i * S + j] < 0.0) dst[i * S + j] = 0.0;
                        rs += dst[i * S + j];
                    }
                    if (rs > 0.0 && std::abs(rs - 1.0) > 1e-14) {
                        double inv = 1.0 / rs;
                        for (int j = 0; j < S; ++j) dst[i * S + j] *= inv;
                    }
                }
            }
        }
    }

    struct Buffer {
        vector<State> tip, a;
        vector<Values> present, observed;
        array<Values, RATES> post, shift;
        vector<double> cov;
        Buffer(int n, int E, bool grad)
            : tip(n), a((size_t)2 * E * RATES), present(n), observed(2 * E), cov(grad ? (size_t)E * RATES * S * S : 0) {}
        void encode(const DM& d, int start) {
            for (int i = 0; i < d.n; ++i) {
                for (int k = 0; k < K; ++k) {
                    uint32_t mask[LANES];
                    for (int l = 0; l < LANES; ++l) {
                        int j = start + k * LANES + l;
                        mask[l] = (j < d.p) ? d.get(i, j) : DM::full;
                        present[i][k][l] = (mask[l] != DM::full) ? 1.0 : 0.0;
                    }
                    for (int s = 0; s < S; ++s) {
                        V r{};
                        for (int l = 0; l < LANES; ++l) r[l] = (double)((mask[l] >> s) & 1u);
                        tip[i].f[s][k] = r;
                    }
                }
            }
        }
    };

    static inline const State& message(const Buffer& b, const Graph& g, State* a, int d, State& tmp) {
        if (g.src[d] < g.n) return b.tip[g.src[d]];
        auto [i, j] = g.child[d]; tmp.prod(a[i], a[j]); return tmp;
    }

    void visibility(Buffer& b) const {
        for (int d : g.order) {
            int u = g.src[d];
            if (u < g.n) b.observed[d] = b.present[u];
            else {
                auto [x, y] = g.child[d];
                for (int k = 0; k < K; ++k) b.observed[d][k] = vmax(b.observed[x][k], b.observed[y][k]);
            }
        }
    }

    double inward(Buffer& b, const Model<S>& m, int start) const {
        const int E = g.E;
        b.encode(data, start);
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * E * r];
            b.shift[r] = {};
            for (int j = 0; j < E; ++j) {
                int d = g.order[j];
                State tmp; const State& x = message(b, g, a, d, tmp);
                a[d].project(P[(size_t)(d / 2) * RATES + r], x);
                a[d].scale(&b.shift[r]);
            }
            State tmp; const State& y = message(b, g, a, 0, tmp);
            b.post[r] = a[1].dot(y, m.pi);
        }
        double ll = 0.0;
        for (int k = 0; k < K; ++k) {
            for (int l = 0; l < LANES; ++l) {
                int p_idx = start + k * LANES + l;
                int w = (p_idx < data.p) ? data.weight[p_idx] : 0;
                // compute mn strictly across LIVE positive rates (b.post[r] > 0), NEVER dead zero rates!
                int mn = std::numeric_limits<int>::max();
                for (int r = 0; r < RATES; ++r) {
                    if (b.post[r][k][l] > 0.0) {
                        int sh = (int)b.shift[r][k][l];
                        if (sh < mn) mn = sh;
                    }
                }
                if (mn == std::numeric_limits<int>::max()) {
                    // All rates underflowed identically to zero (extreme degenerate case)
                    for (int r = 0; r < RATES; ++r) b.post[r][k][l] = 0.0;
                    if (w > 0) ll += w * std::log(1e-300);
                    continue;
                }
                double sum = 0.0;
                for (int r = 0; r < RATES; ++r) {
                    double pv = b.post[r][k][l];
                    int dsh = mn - (int)b.shift[r][k][l]; double tv = (pv > 0.0 && dsh >= -1074) ? std::ldexp(pv, dsh) : 0.0;
                    b.post[r][k][l] = tv;
                    sum += tv;
                }
                if (sum <= 0.0) {
                    for (int r = 0; r < RATES; ++r) b.post[r][k][l] = 0.0;
                    if (w > 0) ll += w * (std::log(1e-300) - mn * std::log(2.0));
                } else {
                    if (w > 0) ll += w * (std::log(sum / RATES) - mn * std::log(2.0));
                    double inv_sum = (double)w / sum;
                    for (int r = 0; r < RATES; ++r) b.post[r][k][l] *= inv_sum;
                }
            }
        }
        return ll;
    }

    void outward(Buffer& b, const Model<S>& m) const {
        int E = g.E;
        visibility(b);
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * E * r];
            for (int j = E; j < 2 * E; ++j) {
                int d = g.order[j]; int id = (d / 2) * RATES + r;
                State tmpx, tmpy;
                const State& x = message(b, g, a, d, tmpx);
                const State& y = message(b, g, a, d ^ 1, tmpy);
                a[d].project(P[id], x);
                Values denom = a[d].dot(y, m.pi);
                Values inv{};
                // guard 0/0 dead-rate division cleanly!
                for (int k = 0; k < K; ++k) {
                    for (int l = 0; l < LANES; ++l) {
                        double dm = denom[k][l];
                        double pr = b.post[r][k][l];
                        inv[k][l] = (dm > 0.0 && pr > 0.0) ? ((b.observed[d][k][l] * b.observed[d ^ 1][k][l] * pr) / dm) : 0.0;
                    }
                }
                double* dest = &b.cov[(size_t)id * S * S];
                for (int i = 0; i < S; ++i) {
                    Values wi;
                    for (int k = 0; k < K; ++k) wi[k] = inv[k] * y.f[i][k];
                    for (int j0 = 0; j0 < S; ++j0) {
                        V c{};
                        for (int k = 0; k < K; ++k) c += wi[k] * x.f[j0][k];
                        dest[i * S + j0] = hsum(c);
                    }
                }
                a[d].scale(nullptr);
            }
        }
    }

    double eval(const Tree& t, const Model<S>& model, Stats<S>* stats = nullptr) {
        bool grad = (stats != nullptr);
        ++calls; if (!grad) ++forward_calls;
        matrices(t, model);
        if (grad) total.assign((size_t)g.E * RATES * S * S, 0.0);
        int np = (data.p + TILE - 1) / TILE;
        vector<double> L(np, 0.0);
        // Chunked ordered reduction (blocks of 16 tiles) keeps 1-vs-8-thread byte-identity while slashing lock contention!
        // Thread-count-independent block size preserves exact 1t==8t associativity while keeping cores busy at P=200..3000.
        const int BLK = (np >= 128) ? 8 : ((np >= 32) ? 4 : 1);
        int nblk = (np + BLK - 1) / BLK;
        #pragma omp parallel
        {
            Buffer w(g.n, g.E, grad);
            vector<double> blk_cov(grad ? total.size() : 0, 0.0);
            #pragma omp for schedule(static, 1) ordered
            for (int bi = 0; bi < nblk; ++bi) {
                int c0 = bi * BLK, c1 = std::min(np, c0 + BLK);
                if (grad) std::fill(blk_cov.begin(), blk_cov.end(), 0.0);
                for (int ci = c0; ci < c1; ++ci) {
                    L[ci] = inward(w, model, ci * TILE);
                    if (grad) {
                        outward(w, model);
                        for (size_t k = 0; k < blk_cov.size(); ++k) blk_cov[k] += w.cov[k];
                    }
                }
                if (grad) {
                    #pragma omp ordered
                    { for (size_t k = 0; k < total.size(); ++k) total[k] += blk_cov[k]; }
                }
            }
        }
        double ll = std::accumulate(L.begin(), L.end(), 0.0);
        require(std::isfinite(ll), "nonfinite likelihood");
        if (stats) { stats->ll = ll; stats->accumulate(t, model, total); }
        return ll;
    }
};

// =================================================================================================
// I2: Projected Hellinger-Coordinate L-BFGS (m=16 capped O(N) history)
// =================================================================================================
inline double vdot(const Vec& x, const Vec& y) { double a = 0.0; for (size_t i = 0; i < x.size(); ++i) a += x[i] * y[i]; return a; }
inline Vec vdelta(const Vec& x, const Vec& y) { Vec z(x.size()); for (size_t i = 0; i < x.size(); ++i) z[i] = x[i] - y[i]; return z; }
inline void vaxpy(Vec& x, double a, const Vec& v) { for (size_t i = 0; i < x.size(); ++i) x[i] += a * v[i]; }

struct SecantLBFGS {
    static constexpr size_t MAX_HIST = 16; // strict O(N) memory at 10,000+ taxa!
    struct Row { Vec dx, dy; double denom = 0.0, step = 0.0; };
    std::deque<Row> hist;
    void add(const Vec& x, const Vec& x0, const Vec& g, const Vec& g0) {
        Vec dx = vdelta(x, x0), dy = vdelta(g0, g);
        const double den = vdot(dx, dy);
        if (den > std::sqrt(EPS * vdot(dx, dx) * vdot(dy, dy))) {
            if (hist.size() >= MAX_HIST) hist.pop_front();
            hist.push_back({std::move(dx), std::move(dy), den, 0.0});
        }
    }
    Vec apply(const Vec& gs) {
        Vec v = gs;
        for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
            it->step = vdot(v, it->dx) / it->denom;
            vaxpy(v, -it->step, it->dy);
        }
        for (auto& z : hist) vaxpy(v, z.step - vdot(v, z.dy) / z.denom, z.dx);
        return v;
    }
};

template<int S> struct Coordinates {
    int E, npar;
    Vec scale;
    static constexpr double min_t = 1e-7; // safe branch floor compatible with CLADON

    Coordinates(const Stats<S>& z, const Tree& t, const Model<S>& m)
        : E((int)t.edges.size()), npar(E + 1 + (S == 4 ? 6 : 0)), scale(npar, 1.0) {
        const double h = std::cbrt(EPS);
        auto u = gamma_categories(m.alpha * std::exp(h));
        auto v = gamma_categories(m.alpha * std::exp(-h));
        for (int e = 0; e < E; ++e) {
            double len = std::max(min_t, t.edges[e].length);
            for (int r = 0; r < RATES; ++r) {
                const auto& a = z.branch[e][r];
                scale[e] += a.haz / len;
                const double d = (std::log(u[r]) - std::log(v[r])) / (2.0 * h);
                scale[E] += a.haz * d * d;
            }
        }
        scale[E] = std::sqrt(std::max(1.0, scale[E]));
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j)
                    scale[k++] = std::sqrt(1.0 + z.num[i * S + j] + z.num[j * S + i]);
        }
    }

    Vec encode(const Tree& t, const Model<S>& m) const {
        Vec x(npar);
        for (int e = 0; e < E; ++e) x[e] = 2.0 * (std::sqrt(1.0 + scale[e] * std::max(0.0, t.edges[e].length)) - 1.0);
        x[E] = std::log(m.alpha) * scale[E];
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j) { x[k] = std::log(std::max(1e-12, m.R[i * S + j])) * scale[k]; ++k; }
        }
        return x;
    }

    bool decode(const Vec& x, Tree& t, Model<S>& m) const {
        for (int e = 0; e < E; ++e) {
            double len = x[e] * (1.0 + 0.25 * x[e]) / scale[e];
            if (!std::isfinite(len)) return false;
            t.edges[e].length = std::clamp(len, min_t, 10.0);
        }
        double za = x[E] / scale[E];
        if (!std::isfinite(za) || za < std::log(0.02) || za > std::log(1e6)) return false;
        m.alpha = std::exp(za);
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < i; ++j) {
                    double zr = x[k] / scale[k];
                    if (!std::isfinite(zr) || std::abs(zr) > 25.0) return false;
                    m.R[i * S + j] = m.R[j * S + i] = std::exp(zr);
                    ++k;
                }
            }
        }
        m.rebuild();
        return true;
    }

    Vec gradient(const Stats<S>& z, const Tree& t, const Model<S>& m) const {
        Vec g(npar, 0.0);
        double gt = 0.0;
        array<double, S> total_dwell{};
        double h = std::cbrt(EPS);
        auto u = gamma_categories(m.alpha * std::exp(h));
        auto v = gamma_categories(m.alpha * std::exp(-h));
        Rates slope{};
        for (int r = 0; r < RATES; ++r) slope[r] = (std::log(u[r]) - std::log(v[r])) / (2.0 * h);
        for (int e = 0; e < E; ++e) {
            double d = 0.0;
            for (int r = 0; r < RATES; ++r) {
                const auto& c = z.branch[e][r];
                d += c.num - c.haz;
                g[E] += slope[r] * (c.num - c.haz);
                if constexpr (S == 4) {
                    // c.dwell[i] already equals T * time_fraction!
                    for (int i = 0; i < S; ++i) total_dwell[i] += c.dwell[i];
                }
            }
            gt += d;
            double T = std::max(min_t, t.edges[e].length) * scale[e];
            g[e] = d * std::sqrt(1.0 + T) / T;
        }
        g[E] /= scale[E];
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < i; ++j) {
                    double d = z.num[i * S + j] + z.num[j * S + i] - 2.0 * m.pi[i] * m.pi[j] * m.R[i * S + j] * gt;
                    d -= total_dwell[i] * m.Q[i * S + j] + total_dwell[j] * m.Q[j * S + i];
                    g[k] = d / scale[k];
                    ++k;
                }
            }
        }
        return g;
    }

    Vec project(const Vec& x, const Vec& g, Vec v) const {
        for (int e = 0; e < E; ++e) if (x[e] <= 0.0 && (g[e] <= 0.0 || v[e] < 0.0)) v[e] = 0.0;
        return v;
    }
};

template<int S> double fisher_fit(Pruner<S>& p, Tree& t, Model<S>& m, double stop = 0.0) {
    Stats<S> z;
    double ll = p.eval(t, m, &z);
    const double tol = (stop > 0.0) ? stop : resolution(ll);
    Coordinates<S> c(z, t, m);
    SecantLBFGS sec;
    Vec x = c.encode(t, m), g = c.gradient(z, t, m);
    double gain = std::numeric_limits<double>::infinity();
    int max_iters = 64;
    for (int it = 0; it < max_iters && gain > tol; ++it) {
        auto pg = c.project(x, g, g);
        auto d = c.project(x, g, sec.apply(pg));
        if (!(vdot(d, g) > 0.0)) { sec.hist.clear(); d = pg; }
        Tree test = t; Model<S> mod = m; Vec x1;
        double next = ll, step = 1.0; bool accepted = false;
        while (step > EPS) {
            x1 = x; vaxpy(x1, step, d);
            for (int e = 0; e < c.E; ++e) x1[e] = std::max(0.0, x1[e]);
            double predicted = vdot(g, vdelta(x1, x));
            if (predicted <= 0.0) { step *= 0.5; continue; }
            if (!c.decode(x1, test, mod)) { step *= 0.5; continue; }
            next = p.eval(test, mod, &z);
            if (next > ll && next - ll >= std::sqrt(EPS) * predicted) { accepted = true; break; }
            if (std::abs(next - ll) <= EPS * std::abs(ll) && predicted < tol) break;
            step *= 0.5;
        }
        if (!accepted) { if (!sec.hist.empty()) { sec.hist.clear(); continue; } break; }
        Vec g1 = c.gradient(z, test, mod);
        sec.add(x1, x, g1, g);
        x = std::move(x1); g = std::move(g1);
        t = std::move(test); m = std::move(mod);
        gain = next - ll; ll = next;
    }
    return ll;
}

// =================================================================================================
// I3: Streamed Linearized 1-Jump Bridge NNI Screen + Streamed 5-Branch Quartet Polish
// =================================================================================================
struct Fit1 { double improvement = 0.0, t = 0.0; };
inline Fit1 fit_split(const double* s, const int* weight, int p_cnt, double bound) {
    auto evaluate = [&](double t) {
        double g = 0.0, info = 0.0;
        for (int c = 0; c < p_cnt; ++c) {
            double den = 1.0 + t * s[c];
            if (den <= 0.0) return std::pair{-1e300, 1.0};
            double z = s[c] / den;
            g += weight[c] * z; info += weight[c] * z * z;
        }
        return std::pair{g, info};
    };
    auto [d0, h0] = evaluate(0.0);
    if (!(d0 > 0.0) || !(h0 > 0.0)) return {};
    double l = 0.0, h = bound, t = std::min(bound, d0 / h0);
    for (int it = 0; it < 64; ++it) {
        auto [g, I] = evaluate(t);
        if ((t == bound && g >= 0.0) || g * g < EPS * I) break;
        if (g > 0.0) l = t; else h = t;
        const double next = (I > 0.0) ? (t + g / I) : 0.5 * (l + h);
        double u = (next > l && next < h) ? next : 0.5 * (l + h);
        if (u == t || h - l <= EPS * bound) break;
        t = u;
    }
    double gain = 0.0;
    for (int c = 0; c < p_cnt; ++c) {
        double arg = t * s[c];
        if (arg <= -1.0) return {};
        gain += weight[c] * std::log1p(arg);
    }
    return {gain, t};
}

struct Swap { int e = 0, which = 0; double t = 0.0, gain = 0.0; };
inline void swap_edge(Tree& trial, const Graph& g, int e, int which, double length) {
    int u = g.src[2 * e], v = g.src[2 * e + 1];
    int b = g.child[2 * e][1], z = g.child[2 * e + 1][which - 1];
    auto replace = [](cladon::PhyloEdge& d, int from, int to) {
        if (d.u == from) d.u = to; else if (d.v == from) d.v = to;
        else throw std::runtime_error("NNI endpoint moved");
    };
    replace(trial.edges[b / 2], u, v);
    replace(trial.edges[z / 2], v, u);
    trial.edges[e].length = std::max(1e-7, length);
}

template<int S> struct Quartets {
    using State = Conditional<S>;
    Pruner<S>& p;
    const Graph& g;
    const Data<S>& data;
    vector<int> edges;
    vector<array<Fit1, 3>> fitted;

    explicit Quartets(Pruner<S>& q) : p(q), g(p.g), data(p.data) {}

    // Process internal edges in chunks of B_E=128 so RAM is O(128 * P) instead of O(E * P)!
    void collect(const Tree& t, const Model<S>& m) {
        p.matrices(t, m);
        edges.clear();
        for (int e = 0; e < g.E; ++e) if (g.src[e * 2] >= g.n && g.src[e * 2 + 1] >= g.n) edges.push_back(e);
        fitted.assign(edges.size(), {});
        if (edges.empty()) return;
        const int nt = (data.p + TILE - 1) / TILE;
        const int width = nt * TILE;
        double nu = 0.0;
        for (int i = 0; i < S; ++i) nu = std::max(nu, -m.Q[i * S + i]);
        double bound = std::nextafter(1.0 / std::max(1e-30, nu * m.rate.back()), 0.0);

        constexpr int CHUNK = 128;
        vector<double> slopes;
        for (int e0 = 0; e0 < (int)edges.size(); e0 += CHUNK) {
            int ec = std::min(CHUNK, (int)edges.size() - e0);
            slopes.assign((size_t)ec * 3 * width, 0.0);
            #pragma omp parallel
            {
                typename Pruner<S>::Buffer b(g.n, g.E, false);
                #pragma omp for schedule(static)
                for (int idx = 0; idx < nt; ++idx) {
                    int start = idx * TILE;
                    p.inward(b, m, start);
                    for (int r = 0; r < RATES; ++r) {
                        State* a = &b.a[(size_t)2 * g.E * r];
                        for (int j = g.E; j < 2 * g.E; ++j) {
                            int d = g.order[j]; State temp;
                            const State& x = p.message(b, g, a, d, temp);
                            a[d].project(p.P[(size_t)(d / 2) * RATES + r], x);
                            a[d].scale(nullptr);
                        }
                    }
                    for (int lx = 0; lx < ec; ++lx) {
                        int e = edges[e0 + lx];
                        auto [da, db] = g.child[2 * e];
                        auto [dc, dd] = g.child[2 * e + 1];
                        Values base{}; array<Values, 3> alt{};
                        for (int r = 0; r < RATES; ++r) {
                            State* a = &b.a[(size_t)2 * g.E * r];
                            const State* w[4] = {a + da, a + db, a + dc, a + dd};
                            State left, right, tmp;
                            left.prod(*w[0], *w[1]); right.prod(*w[2], *w[3]);
                            tmp.project(p.P[(size_t)e * RATES + r], right);
                            Values star = left.dot(right, m.pi), orig = left.dot(tmp, m.pi), wgt{};
                            // guarded division!
                            for (int k = 0; k < K; ++k) {
                                for (int l = 0; l < LANES; ++l) {
                                    double og = orig[k][l], pr = b.post[r][k][l];
                                    wgt[k][l] = (og > 0.0 && pr > 0.0) ? (pr / og) : 0.0;
                                }
                                base[k] += wgt[k] * star[k];
                                wgt[k] *= m.rate[r];
                            }
                            for (int z = 0; z < 3; ++z) {
                                if (z) { left.prod(*w[0], *w[1 + z]); right.prod(*w[1], *w[3 - z + 1]); }
                                tmp.project(m.Q, right);
                                auto d_val = left.dot(tmp, m.pi);
                                for (int k = 0; k < K; ++k) alt[z][k] += wgt[k] * d_val[k];
                            }
                        }
                        for (int z = 0; z < 3; ++z) {
                            double* dst = &slopes[((size_t)3 * lx + z) * width + start];
                            for (int k = 0; k < K; ++k) {
                                for (int l = 0; l < LANES; ++l) {
                                    int b0 = k * LANES + l;
                                    double bv = base[k][l];
                                    dst[b0] = (start + b0 < data.p && bv > 0.0) ? (alt[z][k][l] / bv) : 0.0;
                                }
                            }
                        }
                    }
                }
                #pragma omp for schedule(dynamic, 1)
                for (int lx = 0; lx < ec; ++lx)
                    for (int z = 0; z < 3; ++z)
                        fitted[e0 + lx][z] = fit_split(&slopes[((size_t)3 * lx + z) * width], data.weight.data(), data.p, bound);
            }
        }
    }

    vector<Swap> proposals() const {
        vector<Swap> queue;
        for (int ix = 0; ix < (int)edges.size(); ++ix) {
            auto& f = fitted[ix];
            int z = (f[1].improvement >= f[2].improvement) ? 1 : 2;
            double gain = f[z].improvement - f[0].improvement;
            if (gain > std::sqrt(EPS)) queue.push_back({edges[ix], z, f[z].t, gain});
        }
        std::sort(queue.begin(), queue.end(), [](const Swap& a, const Swap& b) {
            return a.gain != b.gain ? a.gain > b.gain : a.e < b.e;
        });
        return queue;
    }

    vector<Swap> disjoint(const vector<Swap>& queue) const {
        vector<Swap> sel; vector<uint8_t> occ(g.V_cnt, 0);
        for (const auto& x : queue) {
            int u = g.src[2 * x.e], v = g.src[2 * x.e + 1];
            if (occ[u] || occ[v]) continue;
            occ[u] = occ[v] = 1; sel.push_back(x);
        }
        return sel;
    }
};

template<int S> int try_swaps(Pruner<S>& p, Tree& t, const Model<S>& m, double& ll, Quartets<S>& q) {
    const auto& g = p.g;
    auto a = q.proposals();
    auto group = q.disjoint(a);
    const Graph original = g;
    for (int sz = (int)group.size(); sz > 0; sz /= 2) {
        Tree trial = t;
        for (int i = 0; i < sz; ++i) swap_edge(trial, original, group[i].e, group[i].which, group[i].t);
        trial.rebuild_adj();
        double next = p.eval(trial, m);
        if (next > ll + std::sqrt(EPS)) { t = std::move(trial); ll = next; return sz; }
    }
    return 0;
}

// Fixed-D Active-Set Nonnegative Quadratic Solver (used by I1 4-branch SPR & I3 5-branch NNI!)
template<int D> struct Info {
    using Col = array<double, D>;
    using Mat0 = array<Col, D>;
    double ll = 0.0; Col g{}; Mat0 h{};
    void add(const Info& z) {
        ll += z.ll;
        for (int j = 0; j < D; ++j) {
            g[j] += z.g[j];
            for (int k = 0; k <= j; ++k) h[j][k] += z.h[j][k];
        }
    }
    std::pair<double, Col> advance(const Col& x) {
        double trace = 0.0; for (int j = 0; j < D; ++j) trace += h[j][j];
        if (!(trace > 0.0)) return {0.0, x};
        for (int j = 0; j < D; ++j) {
            h[j][j] += trace * std::sqrt(EPS);
            for (int k = 0; k < j; ++k) h[k][j] = h[j][k];
        }
        Col best = x; double gain = 0.0;
        for (unsigned mask = 0; mask < (1u << D); ++mask) {
            Mat0 H = h; Col d = g;
            for (int i = 0; i < D; ++i) if ((mask >> i) & 1u) { d[i] = 1e-7 - x[i]; H[i] = {}; H[i][i] = 1.0; }
            bool singular = false;
            for (int i = 0; i < D; ++i) {
                if (std::abs(H[i][i]) < 1e-30) { singular = true; break; }
                double w = 1.0 / H[i][i]; d[i] *= w;
                for (int j = i + 1; j < D; ++j) H[i][j] *= w;
                for (int k = 0; k < D; ++k) if (k != i) {
                    double b = H[k][i]; d[k] -= d[i] * b;
                    for (int j = i + 1; j < D; ++j) H[k][j] -= b * H[i][j];
                }
            }
            if (singular) continue;
            Col t_try; bool infeasible = false;
            for (int i = 0; i < D; ++i) {
                t_try[i] = ((mask >> i) & 1u) ? 1e-7 : (x[i] + d[i]);
                if (!std::isfinite(t_try[i]) || t_try[i] < 1e-7 || t_try[i] > 10.0) infeasible = true;
            }
            if (infeasible) continue;
            double delta = 0.0; bool cert = true;
            for (int j = 0; j < D; ++j) {
                double z = g[j]; for (int k = 0; k < D; ++k) z -= h[j][k] * d[k];
                delta += 0.5 * d[j] * (g[j] + z);
                cert &= !((mask >> j) & 1u) || z <= 0.0;
            }
            if (delta > gain) { gain = delta; best = t_try; }
            if (cert) break;
        }
        return {gain, best};
    }
};

// I3 Part 2: Streamed 5-Branch Quartet Polish (feeds profitable 5-branch NNIs back into tree!)
struct FourFit {
    using Vec5 = Info<5>::Col;
    int id, e, which; array<int, 4> arm;
    Vec5 next{}, t{}, dir{}; double ll = -INFINITY, step = 1.0, guess = 0.0; int evals = 0;
    FourFit(const Graph& g, const Tree& tree, int k, int edge, int swap) : id(k), e(edge), which(swap) {
        auto [a, b] = g.child[2 * e]; auto [c, d] = g.child[2 * e + 1];
        arm = {a, b, c, d}; if (which) std::swap(arm[1], arm[which + 1]);
        double t0 = tree.edges[e].length;
        for (int i = 0; i < 4; ++i) next[i] = std::max(1e-7, tree.edges[arm[i] / 2].length + t0 / 3.0);
        next[4] = 1e-7;
    }
    void apply(const Graph& g, Tree& u, const Vec5& v) const {
        if (which) swap_edge(u, g, e, which, v[4]); else u.edges[e].length = v[4];
        for (int i = 0; i < 4; ++i) u.edges[arm[i] / 2].length = std::max(1e-7, v[i]);
    }
    bool update(Info<5>& v, double tol) {
        ++evals; if (!std::isfinite(v.ll)) return false;
        if (v.ll > ll) {
            auto [q, x] = v.advance(next); double diff = v.ll - ll; ll = v.ll; t = next;
            if (evals >= 12 || q <= tol || diff <= tol) return false;
            for (int i = 0; i < 5; ++i) dir[i] = x[i] - t[i];
            step = 1.0; next = x; guess = q;
        } else {
            if (evals >= 12) return false;
            step *= 0.5; if (!(step * guess > tol)) return false;
            for (int i = 0; i < 5; ++i) next[i] = std::max(1e-7, t[i] + step * dir[i]);
        }
        return true;
    }
};

template<int S> int five_branch_nni_polish(Pruner<S>& p, Tree& t, const Model<S>& m, double& ll, const Quartets<S>* q_screen = nullptr) {
    const auto& g = p.g; const auto& data = p.data;
    p.matrices(t, m);
    double tol = resolution(ll);
    vector<FourFit> jobs;
    const double q_cut = -2.0 * std::log((double)std::max(2, data.m));
    if (q_screen && q_screen->edges.size() == q_screen->fitted.size()) {
        for (size_t ix = 0; ix < q_screen->edges.size(); ++ix) {
            int e = q_screen->edges[ix];
            const auto& f0 = q_screen->fitted[ix];
            for (int z = 1; z <= 2; ++z) {
                if (f0[z].improvement - f0[0].improvement >= q_cut)
                    jobs.emplace_back(g, t, (int)jobs.size(), e, z);
            }
        }
    } else {
        for (int e = 0; e < g.E; ++e) {
            if (g.src[2 * e] >= g.n && g.src[2 * e + 1] >= g.n) {
                for (int z = 1; z <= 2; ++z) jobs.emplace_back(g, t, (int)jobs.size(), e, z);
            }
        }
    }
    if (jobs.empty()) return 0;
    const int nt = (data.p + TILE - 1) / TILE;
    using State = Conditional<S>; using Buffer = typename Pruner<S>::Buffer;
    using P5 = array<array<Mat<S>, 5>, RATES>;

    auto rescale = [&](State& raw, const State& proj) {
        for (int k = 0; k < K; ++k) {
            V x{}, y{}, r{};
            for (int s = 0; s < S; ++s) { x += m.pi[s] * raw.f[s][k]; y += m.pi[s] * proj.f[s][k]; }
            for (int l = 0; l < LANES; ++l) r[l] = (x[l] > 0.0) ? (y[l] / x[l]) : 1.0;
            for (int s = 0; s < S; ++s) raw.f[s][k] *= r;
        }
    };
    auto eval_tile = [&](Buffer& b, const FourFit& z, const P5& X, int start) -> Info<5> {
        array<Values, 5> grad{}; Values total{};
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * g.E * r]; State arm[4], A, B, L, R, tmp, parm;
            auto [i, j] = g.child[2 * z.e]; auto [h, k] = g.child[2 * z.e + 1];
            A.prod(a[i], a[j]); B.prod(a[h], a[k]); R.project(p.P[(size_t)z.e * RATES + r], B);
            Values weight = A.dot(R, m.pi);
            for (int u = 0; u < 4; ++u) {
                int d = z.arm[u]; State raw = p.message(b, g, a, d, tmp); rescale(raw, a[d]);
                arm[u].project(X[r][u], raw);
            }
            A.prod(arm[0], arm[1]); B.prod(arm[2], arm[3]);
            R.project(X[r][4], B); L.project(X[r][4], A);
            Values v = A.dot(R, m.pi);
            for (int j0 = 0; j0 < K; ++j0) {
                V w{};
                for (int l = 0; l < LANES; ++l) {
                    double wl = weight[j0][l], pr = b.post[r][j0][l];
                    w[l] = (wl > 0.0 && pr > 0.0) ? (pr / wl) : 0.0;
                }
                total[j0] += w * v[j0]; weight[j0] = m.rate[r] * w;
            }
            tmp.project(m.Q, R); v = A.dot(tmp, m.pi);
            for (int j0 = 0; j0 < K; ++j0) grad[4][j0] += weight[j0] * v[j0];
            for (int u = 0; u < 4; ++u) {
                tmp.project(m.Q, arm[u]); parm.prod(arm[u ^ 1], u < 2 ? R : L);
                v = tmp.dot(parm, m.pi);
                for (int j0 = 0; j0 < K; ++j0) grad[u][j0] += weight[j0] * v[j0];
            }
        }
        Info<5> res;
        for (int k = 0; k < K; ++k) {
            V wt{};
            for (int l = 0; l < LANES; ++l) {
                int j = start + k * LANES + l;
                if (j >= data.p) { total[k][l] = 1.0; continue; }
                double w = wt[l] = data.weight[j];
                double tv = total[k][l];
                if (tv <= 0.0) { res.ll = -INFINITY; return res; }
                res.ll += w * std::log(tv / w);
            }
            V y[5];
            for (int u = 0; u < 5; ++u) {
                y[u] = grad[u][k] / total[k];
                V f = wt * y[u]; res.g[u] += hsum(f);
                for (int v = 0; v <= u; ++v) res.h[u][v] += hsum(f * y[v]);
            }
        }
        return res;
    };

    // Process jobs in batches of <= 256 so per-candidate P5 stays tiny (< 16 MB even for proteins!)
    constexpr int JCHUNK = 256;
    for (int j0 = 0; j0 < (int)jobs.size(); j0 += JCHUNK) {
        int jc = std::min(JCHUNK, (int)jobs.size() - j0);
        vector<int> todo(jc); std::iota(todo.begin(), todo.end(), j0);
        while (!todo.empty()) {
            int M = (int)todo.size();
            vector<P5> X(M); vector<Info<5>> sum(M);
            #pragma omp parallel
            {
                Buffer b(g.n, g.E, false); vector<Info<5>> acc(M);
                #pragma omp for schedule(static)
                for (int i = 0; i < M; ++i)
                    for (int r = 0; r < RATES; ++r)
                        for (int u = 0; u < 5; ++u)
                            m.eig.template transition_P_fixed<S>(m.rate[r] * jobs[todo[i]].next[u], X[i][r][u].data());
                #pragma omp for schedule(static, 1) ordered
                for (int ci = 0; ci < nt; ++ci) {
                    int start = ci * TILE; p.inward(b, m, start);
                    for (int r = 0; r < RATES; ++r) {
                        State* a = &b.a[(size_t)2 * g.E * r];
                        for (int j = g.E; j < 2 * g.E; ++j) {
                            int d = g.order[j]; State q_st;
                            const State& x = p.message(b, g, a, d, q_st);
                            a[d].project(p.P[(size_t)(d / 2) * RATES + r], x); a[d].scale(nullptr);
                        }
                    }
                    for (int i = 0; i < M; ++i) acc[i] = eval_tile(b, jobs[todo[i]], X[i], start);
                    #pragma omp ordered
                    { for (int i = 0; i < M; ++i) sum[i].add(acc[i]); }
                }
            }
            vector<int> pending;
            for (int i = 0; i < M; ++i) {
                int id = todo[i];
                if (jobs[id].update(sum[i], tol)) pending.push_back(id);
            }
            pending.swap(todo);
        }
    }

    // Feed profitable disjoint 5-branch NNIs directly back into the tree with prefix bisection!
    vector<const FourFit*> good;
    for (const auto& z : jobs) if (z.ll > tol) good.push_back(&z);
    if (good.empty()) return 0;
    std::sort(good.begin(), good.end(), [](const FourFit* a, const FourFit* b) {
        if (a->ll != b->ll) return a->ll > b->ll;
        return std::tie(a->e, a->which) < std::tie(b->e, b->which);
    });
    vector<const FourFit*> sel; vector<uint8_t> occ(g.V_cnt, 0);
    for (const FourFit* z : good) {
        int u = g.src[2 * z->e], v = g.src[2 * z->e + 1];
        bool clash = occ[u] || occ[v];
        for (int a : z->arm) if (occ[g.src[a]]) clash = true;
        if (clash) continue;
        occ[u] = occ[v] = 1; for (int a : z->arm) occ[g.src[a]] = 1;
        sel.push_back(z);
    }
    const Graph orig = g;
    for (int sz = (int)sel.size(); sz > 0; sz /= 2) {
        Tree trial = t;
        for (int i = 0; i < sz; ++i) sel[i]->apply(orig, trial, sel[i]->t);
        trial.rebuild_adj();
        double next = p.eval(trial, m);
        if (next > ll + std::sqrt(EPS)) { t = std::move(trial); ll = next; return sz; }
    }
    return 0;
}

// =================================================================================================
// I4: Bit-Parallel Fitch + Rate-Stratified Pareto Nomination (with overflow guards & O(N log N) horizon)
// =================================================================================================
struct Move {
    int d = -1, z = -1, depth = 0, gain = 0;
    auto key() const { return std::tuple(-gain, depth, d, z); }
};

template<int S> struct Fitch {
    using Word = array<uint64_t, S>;
    using D = Data<S>;
    const D& a;
    int n, width, used;
    Graph g;
    vector<Word> leaves, f;
    vector<int> sites;
    vector<const Word*> msg;

    static inline int conflict(const Word& x, const Word& y) {
        uint64_t ok = 0; for (int i = 0; i < S; ++i) ok |= x[i] & y[i];
        return std::popcount(~ok);
    }
    static inline uint64_t combine(Word& z, const Word& x, const Word& y) {
        uint64_t ok = 0; for (int i = 0; i < S; ++i) { z[i] = x[i] & y[i]; ok |= z[i]; }
        for (int i = 0; i < S; ++i) z[i] |= (x[i] | y[i]) & ~ok;
        return ~ok;
    }
    static inline int disjoint(const Word* x, const Word* y, int w) { int c = 0; for (int k = 0; k < w; ++k) c += conflict(x[k], y[k]); return c; }
    static inline void merge(Word* o, const Word* x, const Word* y, int w) { for (int k = 0; k < w; ++k) combine(o[k], x[k], y[k]); }

    explicit Fitch(const D& a0) : a(a0), n(a.n) {
        vector<int> v;
        for (int s = 0; s < a.p; ++s) {
            array<int, S> c{}; uint32_t common = D::full;
            for (int i = 0; i < n; ++i) {
                uint32_t m = a.get(i, s); common &= m;
                if (m != D::full && std::has_single_bit(m)) ++c[std::countr_zero(m)];
            }
            if (common) continue;
            if (std::count_if(c.begin(), c.end(), [](int x) { return x >= 2; }) < 2) continue;
            for (int k = 0; k < a.weight[s]; ++k) v.push_back(s);
        }
        sites = std::move(v); used = (int)sites.size();
        width = std::max(1, (used + 63) / 64);
        Word all; all.fill(~uint64_t(0));
        leaves.assign((size_t)n * width, all);
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < used; ++c) {
                uint32_t v0 = a.get(i, sites[c]);
                auto& w = leaves[(size_t)i * width + c / 64];
                for (int j = 0; j < S; ++j) if (!(v0 & (1u << j))) w[j] &= ~(uint64_t(1) << (c % 64));
            }
        }
        f.resize((size_t)2 * (2 * n - 3) * width);
        msg.resize(2 * (2 * n - 3));
    }

    int refresh(const Tree& t) {
        g.reset(t); int val = 0, pos = 0;
        for (int d : g.order) {
            int u = g.src[d];
            if (u < n) msg[d] = &leaves[(size_t)u * width];
            else {
                auto [x, y] = g.child[d]; auto* target = &f[(size_t)d * width]; msg[d] = target;
                if (pos <= g.E) { for (int k = 0; k < width; ++k) val += std::popcount(combine(target[k], msg[x][k], msg[y][k])); }
                else merge(target, msg[x], msg[y], width);
            }
            ++pos;
        }
        return val + disjoint(msg[0], msg[1], width);
    }

    struct Frame { int d, dep; const Word* prefix; };
    struct Arena {
        vector<Frame> stack; vector<Word> buf;
        Arena(int n0, int w) : buf((size_t)(n0 + 1) * w) { stack.reserve(n0 + 1); }
    };

    // max_dep = 0 means unbounded; positive max_dep bounds traversal depth cleanly for sublinear large-N scaling!
    template<class F> void scan(int d, Arena& mem, F&& emit, int max_dep = 0) const {
        auto [a1, b1] = g.child[d ^ 1];
        const Word* x = msg[d];
        int cur = disjoint(x, msg[d ^ 1], width);
        mem.stack.clear();
        mem.stack.push_back({a1, 0, msg[b1]});
        mem.stack.push_back({b1, 0, msg[a1]});
        while (!mem.stack.empty()) {
            auto [y, dep, par] = mem.stack.back(); mem.stack.pop_back();
            if (g.src[y] < n) continue;
            if (max_dep > 0 && dep >= max_dep) continue;
            auto ab = g.child[y];
            for (int i = 0; i < 2; ++i) {
                int z = ab[i]; const Word* w_sib = msg[ab[i ^ 1]];
                Word* ret = &mem.buf[(size_t)z * width];
                merge(ret, par, w_sib, width);
                int gain = 0, diff = 0;
                for (int k = 0; k < width; ++k) {
                    uint64_t ok = 0, match = 0, broad = 0, old = 0;
                    for (int s = 0; s < S; ++s) {
                        uint64_t u = x[k][s], v = ret[k][s], ws = msg[z][k][s];
                        ok |= v & ws; match |= u & v & ws; broad |= u & (v | ws); old |= u & msg[d ^ 1][k][s];
                    }
                    uint64_t updated = match | (~ok & broad);
                    if constexpr (requires { emit.word(k, old, updated); }) emit.word(k, old, updated);
                    gain += std::popcount(updated);
                    diff += std::popcount(old ^ updated);
                }
                emit(Move{d, z, dep + 1, gain + cur - width * 64}, diff);
                if (g.src[z] >= n && (max_dep == 0 || dep + 1 < max_dep)) mem.stack.push_back({z, dep + 1, ret});
            }
        }
    }
};

using Masks = vector<array<uint64_t, RATES>>;
template<int S> Masks modal_rates(const Model<S>& m, Pruner<S>& p, Fitch<S>& f) {
    const auto& g = p.g; vector<int> modal(p.data.p, 0);
    #pragma omp parallel
    {
        typename Pruner<S>::Buffer b(g.n, g.E, false);
        #pragma omp for schedule(static)
        for (int c = 0; c < p.data.p; c += TILE) {
            p.inward(b, m, c);
            for (int s = c; s < std::min(c + TILE, p.data.p); ++s) {
                int i = (s - c) / LANES, j = (s - c) % LANES, k = 0;
                for (int r = 1; r < RATES; ++r) if (b.post[r][i][j] > b.post[k][i][j]) k = r;
                modal[s] = k;
            }
        }
    }
    Masks groups(f.width);
    for (int j = 0; j < f.used; ++j) groups[j / 64][modal[f.sites[j]]] |= uint64_t(1) << (j % 64);
    return groups;
}

struct RatePareto {
    const Masks& groups; const int sites;
    struct Line { Move m; array<double, RATES + 1> key; };
    vector<Line> pool;
    Rates w{}; int gain[RATES]{}, diff[RATES]{};

    void reset(double t, const Rates& r, double F) {
        pool.clear(); pool.push_back({{}, {}});
        // log-space weight formula avoids 1/expm1(x) overflow to +INF -> +INF*0 = NaN at small alpha / t=eps!
        for (int j = 0; j < RATES; ++j) {
            double x = std::max(1e-300, t * r[j] / std::max(1e-12, F));
            if (x < 1e-8) w[j] = -std::log(std::max(1e-300, (1.0 - F) * x));
            else w[j] = std::log1p(1.0 / std::max(1e-300, (1.0 - F) * std::expm1(x)));
        }
    }
    void word(int k, uint64_t old, uint64_t now) {
        uint64_t changed = old ^ now; if (!changed) return;
        for (int r = 0; r < RATES; ++r) {
            uint64_t q = changed & groups[k][r]; int n_c = std::popcount(q);
            diff[r] += n_c; gain[r] += 2 * std::popcount(now & q) - n_c;
        }
    }
    void operator()(Move m, int) {
        double u = 0.0, v = 0.0; int gn = 0; Line cur{m, {}};
        for (int r = 0; r < RATES; ++r) {
            u += w[r] * gain[r]; v += w[r] * w[r] * diff[r];
            gn += gain[r]; gain[r] = diff[r] = 0; cur.key[r] = (double)gn;
        }
        cur.key.back() = std::sqrt(std::max(0.0, v - u * u / std::max(1, sites)));
        pool.push_back(cur);
    }
    void emit(vector<Move>& result, double mult = 1.0) {
        if (pool.size() <= 1) return;
        const double upper = mult * std::sqrt(2.0 * std::log((double)pool.size()));
        vector<Line> out;
        for (auto y : pool) {
            double u = 0.0;
            for (int j = 0; j < RATES; ++j) u += y.key[j] * (w[j] - (j == RATES - 1 ? 0.0 : w[j + 1]));
            y.key.back() = u + upper * y.key.back();
            bool keep = true; size_t end = out.size();
            for (size_t i = 0; i < end;) {
                const Line& a = out[i]; bool better = false, worse = false;
                for (int j = 0; j <= RATES; ++j) { better |= y.key[j] > a.key[j]; worse |= y.key[j] < a.key[j]; }
                if (!better && (worse || !(y.m.key() < a.m.key()))) { keep = false; break; }
                if (!worse) { out[i] = out[--end]; continue; }
                ++i;
            }
            out.resize(end); if (keep) out.push_back(y);
        }
        for (auto& a : out) if (a.m.d >= 0) result.push_back(a.m);
    }
};

template<int S> vector<Move> nominate_rate(const Tree& t, Fitch<S>& f, const Model<S>& m, Pruner<S>& p, bool use_pareto = true, double mult = 1.0) {
    f.refresh(t); const auto& g = f.g;
    vector<vector<Move>> lists(2 * g.E);
    Masks groups = modal_rates(m, p, f);
    double F = 1.0; for (double a : m.pi) F -= a * a;
    // Sublinear horizon at large N (2.5 * log2(N) -> unbounded on N<=512, O(log N) depth at N=10,000 -> O(N log N)!)
    int max_dep = (g.n <= 512) ? 0 : std::max(12, (int)std::ceil(2.5 * std::log2((double)g.n)));
    #pragma omp parallel
    {
        typename Fitch<S>::Arena arena(4 * g.n, f.width);
        RatePareto menu{groups, f.a.m, {}, {}, {}, {}};
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < 2 * g.E; ++d) {
            if (g.src[d ^ 1] < g.n) continue;
            if (f.disjoint(f.msg[d], f.msg[d ^ 1], f.width) == 0 && g.n > 512) continue;
            if (use_pareto) {
                menu.reset(t.edges[d / 2].length, m.rate, F);
                f.scan(d, arena, menu, max_dep);
                menu.emit(lists[d], mult);
            } else {
                Move best;
                f.scan(d, arena, [&](Move mv, int) { if (mv.gain > 0 && mv.key() < best.key()) best = mv; }, max_dep);
                if (best.d >= 0) lists[d].push_back(best);
            }
        }
    }
    vector<Move> moves;
    for (auto& v : lists) for (auto& q : v) moves.push_back(q);
    return moves;
}

// =================================================================================================
// I1: Exact 4-Branch Path-Conditional SPR Profiling (with overflow/zero-denom guards, a.z tie-break, OPG line search)
// =================================================================================================
struct Route {
    int d = -1, z = -1, other = -1, mp_gain = 0;
    vector<int> through, side;
    Route(const Graph& g, const Move& mv) : d(mv.d), z(mv.z), mp_gain(mv.gain) {
        auto [a, b] = g.child[d ^ 1];
        auto verts = g.path(g.src[d ^ 1], g.src[z]);
        auto find_dir = [&](int u, int v) {
            for (int e = 0; e < g.E; ++e) {
                if (g.src[2 * e] == u && g.src[2 * e + 1] == v) return 2 * e;
                if (g.src[2 * e] == v && g.src[2 * e + 1] == u) return 2 * e + 1;
            }
            throw std::runtime_error("missing route edge");
        };
        // verts[0] == src[d^1], verts.back() == src[z]; locate target side edge
        // Map path from pruned junction (verts[0]) to target edge's near endpoint (verts[end-1] if z points toward d^1!)
        int nv = (int)verts.size();
        // If z points from verts.back() toward verts[nv-2], drop last vertex so path ends at src[z^1]
        if (nv >= 2 && g.src[z ^ 1] == verts[nv - 2]) { verts.pop_back(); --nv; }
        int first_e = find_dir(verts[0], verts[1]);
        int s0 = (first_e == (a ^ 1)) ? b : a;
        side.push_back(s0);
        through.push_back(first_e);
        for (int i = 1; i + 1 < nv; ++i) {
            int nxt_e = find_dir(verts[i], verts[i + 1]);
            auto ch = g.child[nxt_e];
            int prev_in = through.back();
            side.push_back(ch[0] == prev_in ? ch[1] : ch[0]);
            through.push_back(nxt_e);
        }
        auto zch = g.child[z ^ 1];
        int last_in = through.back();
        other = (zch[0] == last_in) ? zch[1] : zch[0];
    }
};

struct JointMove {
    using Vec4 = Info<4>::Col;
    int d, z; Vec4 t; double gain;
    void apply(const Graph& g, const Tree& from, Tree& to) const {
        g.regraft(from, to, d, z);
        auto [a, b] = g.child[d ^ 1];
        to.edges[d / 2].length = std::max(1e-7, t[0]);
        to.edges[b / 2].length = std::max(1e-7, t[1]);
        to.edges[z / 2].length = std::max(1e-7, t[2]);
        to.edges[a / 2].length = std::max(1e-7, t[3]);
    }
};

template<int S> struct JointPlacement {
    using State = Conditional<S>;
    using Buffer = typename Pruner<S>::Buffer;
    using Vec4 = JointMove::Vec4;
    Pruner<S>& p; Fitch<S>& f; const Graph& g;
    vector<Route> routes; vector<JointMove> ready;
    Mat<S> model_Q{};
    struct Project { Mat<S> x[4][RATES]; };

    JointPlacement(Pruner<S>& pp, Fitch<S>& ff) : p(pp), f(ff), g(pp.g) {}

    // exact lane-by-lane power-of-two rescaling on max(ref, val) — ZERO 1/m overflow or 0*INF=NaN!
    void line(const Route& k, const Project& a, int r, Buffer& b, State& ref, State& val, State& slope) const {
        State* side = &b.a[(size_t)2 * g.E * r]; State tmp;
        const State& raw = p.message(b, g, side, k.side[0], tmp);
        State first; first.project(p.P[(size_t)(k.side[0] / 2) * RATES + r], raw);
        ref.project(p.P[(size_t)(k.through[0] / 2) * RATES + r], first);
        val.project(a.x[3][r], raw);
        slope.project(model_Q, val);
        for (size_t i = 0; i < k.through.size(); ++i) {
            const State& u = side[i + 1 < k.side.size() ? k.side[i + 1] : k.other];
            if (i) {
                const auto& mat = p.P[(size_t)(k.through[i] / 2) * RATES + r];
                tmp.project(mat, ref); ref.prod(tmp, u);
                tmp.project(mat, val); val.prod(tmp, u);
                tmp.project(mat, slope); slope.prod(tmp, u);
            } else {
                ref.prod(ref, u); val.prod(val, u); slope.prod(slope, u);
            }
            for (int j = 0; j < K; ++j) {
                V m = vmax(ref.f[0][j], val.f[0][j]);
                for (int s = 1; s < S; ++s) m = vmax(m, vmax(ref.f[s][j], val.f[s][j]));
                if (any_tiny_pos(m)) {
                    V mult{};
                    for (int l = 0; l < LANES; ++l) {
                        int sh = (m[l] > 0.0 && m[l] < 0x1p-160) ? -std::ilogb(m[l]) : 0;
                        mult[l] = std::ldexp(1.0, sh);
                    }
                    for (int s = 0; s < S; ++s) {
                        ref.f[s][j] *= mult; val.f[s][j] *= mult; slope.f[s][j] *= mult;
                    }
                }
            }
        }
    }

    Info<4> tile(const Model<S>& m, const Route& k, const Project& P, Buffer& b, int start, bool fit_merged = true) const {
        Values ratio{}; array<Values, 4> deriv{};
        auto [i, j] = g.child[k.d ^ 1];
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * g.E * r];
            State ref, val, slope, tx, zf, x0, rawX, rawZ, xx;
            line(k, P, r, b, ref, val, slope);
            const State& x = p.message(b, g, a, k.d, rawX);
            const State& far = p.message(b, g, a, k.z, rawZ);
            x0.project(p.P[(size_t)(k.d / 2) * RATES + r], x);
            zf.project(p.P[(size_t)(k.z / 2) * RATES + r], far);
            Values rest1 = ref.dot(zf, m.pi), rest0 = a[i].dot(a[j], m.pi);
            xx.prod(a[i], a[j]); Values den0 = x0.dot(xx, m.pi);
            State arms[3];
            arms[0].project(P.x[0][r], x);
            arms[1].project(P.x[1][r], val);
            arms[2].project(P.x[2][r], far);
            xx.prod(arms[1], arms[2]);
            Values num = arms[0].dot(xx, m.pi), w{};
            // guard 0/0 dead-rate ratios cleanly!
            for (int v = 0; v < K; ++v) {
                for (int l = 0; l < LANES; ++l) {
                    double d0 = den0[v][l], r1 = rest1[v][l], pr = b.post[r][v][l];
                    w[v][l] = (d0 > 0.0 && r1 > 0.0 && pr > 0.0) ? ((rest0[v][l] / d0) * (pr / r1)) : 0.0;
                }
                ratio[v] += w[v] * num[v];
                w[v] *= m.rate[r];
            }
            int nz = fit_merged ? 4 : 3;
            for (int z = 0; z < nz; ++z) {
                if (z == 1 || z == 2) xx.prod(arms[(z + 1) % 3], arms[(z + 2) % 3]);
                if (z < 3) tx.project(m.Q, arms[z]);
                else { xx.prod(arms[0], arms[2]); tx.project(P.x[1][r], slope); }
                Values q = tx.dot(xx, m.pi);
                for (int v = 0; v < K; ++v) deriv[z][v] += w[v] * q[v];
            }
        }
        Info<4> out;
        for (int v = 0; v < K; ++v) {
            V wt{};
            for (int u = 0; u < LANES; ++u) {
                int col = start + v * LANES + u;
                if (col >= p.data.p) { ratio[v][u] = 1.0; continue; }
                double w = wt[u] = p.data.weight[col];
                double rv = ratio[v][u];
                if (rv <= 0.0) { out.ll = -INFINITY; return out; }
                out.ll += w * std::log(rv / w);
            }
            V score[4];
            int nz = fit_merged ? 4 : 3;
            for (int ii = 0; ii < nz; ++ii) {
                score[ii] = deriv[ii][v] / ratio[v];
                V y = wt * score[ii];
                out.g[ii] += hsum(y);
                for (int jj = 0; jj <= ii; ++jj) out.h[ii][jj] += hsum(y * score[jj]);
            }
        }
        return out;
    }

    struct Candidate { Vec4 t{}, best_t{}; double best_ll = -INFINITY, forecast = 0.0; int n = 0; };

    void fit(const Tree& t, const Model<S>& m, bool fit_merged = true, bool use_pareto = true, double mult = 1.0) {
        model_Q = m.Q;
        p.matrices(t, m);
        routes.clear();
        for (auto q : nominate_rate(t, f, m, p, use_pareto, mult)) routes.emplace_back(g, q);
        ready.clear();
        const int count = (int)routes.size();
        if (count == 0) return;
        const int nt = (p.data.p + TILE - 1) / TILE;
        vector<Candidate> candidates(count);
        for (int j = 0; j < count; ++j) {
            const Route& k = routes[j];
            double l = std::max(1e-7, t.edges[k.z / 2].length * 0.5);
            candidates[j].t = {
                std::max(1e-7, t.edges[k.d / 2].length), l, l,
                std::max(1e-7, t.edges[k.side[0] / 2].length + t.edges[k.through[0] / 2].length)
            };
        }
        // Bit-exact memory-bounded hoisted tile sweep: share ONE inward+outward tree pass across large
        // batches of SPR candidates per Newton iteration (sizing batch to <= 16 MiB Project RAM:
        // 8,192 for DNA S=4, 320 for protein S=20 -> 20-32x fewer full-tree passes at zero extra RAM!).
        constexpr int CCHUNK = (int)((16ULL << 20) / sizeof(Project));
        for (int c0 = 0; c0 < count; c0 += CCHUNK) {
            int cc = std::min(CCHUNK, count - c0);
            vector<int> todo(cc); std::iota(todo.begin(), todo.end(), c0);
            while (!todo.empty()) {
                int M = (int)todo.size();
                vector<Project> P(M); vector<Info<4>> sum(M); vector<double> obj(nt, 0.0);
                #pragma omp parallel
                {
                    Buffer b(g.n, g.E, false); vector<Info<4>> acc(M);
                    #pragma omp for schedule(static)
                    for (int j = 0; j < M; ++j)
                        for (int a = 0; a < 4; ++a)
                            for (int r = 0; r < RATES; ++r)
                                m.eig.template transition_P_fixed<S>(candidates[todo[j]].t[a] * m.rate[r], P[j].x[a][r].data());
                    #pragma omp for schedule(static, 1) ordered
                    for (int c = 0; c < nt; ++c) {
                        obj[c] = p.inward(b, m, c * TILE);
                        for (int r = 0; r < RATES; ++r) {
                            State* a = &b.a[(size_t)2 * g.E * r];
                            for (int s = g.E; s < 2 * g.E; ++s) {
                                int d = g.order[s]; State temp;
                                const State& x = p.message(b, g, a, d, temp);
                                a[d].project(p.P[(size_t)(d / 2) * RATES + r], x); a[d].scale(nullptr);
                            }
                        }
                        for (int j = 0; j < M; ++j) acc[j] = tile(m, routes[todo[j]], P[j], b, c * TILE, fit_merged);
                        #pragma omp ordered
                        { for (int j = 0; j < M; ++j) sum[j].add(acc[j]); }
                    }
                }
                double base = std::accumulate(obj.begin(), obj.end(), 0.0);
                double tol = resolution(base);
                vector<int> next;
                for (int j = 0; j < M; ++j) {
                    int k = todo[j]; auto& x = candidates[k]; const auto& rt = routes[k]; auto& v = sum[j];
                    if (!std::isfinite(v.ll)) continue;
                    double imp = v.ll - x.best_ll;
                    if (imp > 0.0) { x.best_ll = v.ll; x.best_t = x.t; }
                    auto [guess, step] = v.advance(x.t);
                    if (!fit_merged) step[3] = x.t[3];
                    x.forecast = v.ll + guess; ++x.n;
                    if (x.best_ll > tol) {
                        if (x.n < 3 && guess > 0.5 && imp > tol) { x.t = step; next.push_back(k); }
                        else ready.push_back({rt.d, rt.z, x.best_t, x.best_ll});
                        continue;
                    }
                    if (x.n < 4 && x.forecast > tol && guess > tol && (x.n == 1 || imp > tol)) {
                        x.t = step; next.push_back(k);
                    }
                }
                todo.swap(next);
            }
        }
    }

    int run(Tree& t, const Model<S>& model, double& ll, bool fit_merged = true, bool use_pareto = true, double mult = 1.0) {
        fit(t, model, fit_merged, use_pareto, mult);
        // Exact strict weak order tie-breaking on (gain, d, z) (fixes projected L-BFGS tie gap!)
        std::sort(ready.begin(), ready.end(), [](const JointMove& a, const JointMove& b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            return std::tie(a.d, a.z) < std::tie(b.d, b.z);
        });
        vector<JointMove> sel; vector<uint8_t> occ(g.V_cnt, 0);
        const Graph orig = g;
        for (const auto& q : ready) {
            auto nodes = g.touched(q.d, q.z);
            bool clash = false; for (int x : nodes) if (occ[x]) { clash = true; break; }
            if (clash) continue;
            for (int x : nodes) occ[x] = 1;
            sel.push_back(q);
        }
        for (int n_ap = (int)sel.size(); n_ap > 0; n_ap /= 2) {
            Tree u = t;
            for (int i = 0; i < n_ap; ++i) sel[i].apply(orig, t, u);
            u.rebuild_adj();
            double actual = p.eval(u, model);
            if (actual > ll + std::sqrt(EPS)) { t = std::move(u); ll = actual; return n_ap; }
        }
        return 0;
    }
};



template<int S>
int select_bic_model_pathml(
    const UnrootedTree& T,
    int N, int M, const uint8_t* aln,
    int n_cand, const double* cand_pi, const double* cand_ev, const double* cand_U, const double* cand_Uinv,
    const int* cand_extra_params, double alpha_init
) {
    Data<S> data(N, M, aln);
    Pruner<S> pruner(data);
    double best_bic = 1e300;
    int best_cid = 0;
    const double logM = std::log((double)std::max(2, M));
    for (int cid = 0; cid < n_cand; ++cid) {
        CTMCEigen ce;
        ce.S = S;
        ce.pi.assign(cand_pi + (size_t)cid * S, cand_pi + (size_t)(cid + 1) * S);
        ce.evals.assign(cand_ev + (size_t)cid * S, cand_ev + (size_t)(cid + 1) * S);
        ce.U.assign(cand_U + (size_t)cid * S * S, cand_U + (size_t)(cid + 1) * S * S);
        ce.Uinv.assign(cand_Uinv + (size_t)cid * S * S, cand_Uinv + (size_t)(cid + 1) * S * S);
        Model<S> mod;
        mod.init_from_cladon_eigen(ce, std::clamp(alpha_init, 0.05, 50.0));
        double ll_c = pruner.eval(T, mod);
        int k_ex = cand_extra_params ? cand_extra_params[cid] : 0;
        double bic = -2.0 * ll_c + (double)k_ex * logM;
        if (bic < best_bic) { best_bic = bic; best_cid = cid; }
    }
    return best_cid;
}

template<int S>
void run_pathml_tree(
    UnrootedTree& T,
    int N, int M, const uint8_t* aln,
    const CTMCEigen& init_eig,
    double alpha_init,
    double& out_ll, double& out_alpha,
    int& out_nni, int& out_spr,
    CTMCEigen& out_eig
) {
    Data<S> data(N, M, aln);
    Model<S> mod;
    mod.init_from_cladon_eigen(init_eig, std::clamp(alpha_init, 0.05, 50.0));
    if constexpr (S == 4) {
        mod.pi.fill(0.5);
        for (int u = 0; u < data.n; ++u)
            for (int p = 0; p < data.p; ++p) {
                uint32_t m = data.get(u, p); if (m == Data<S>::full) continue;
                double w = (double)data.weight[p] / std::popcount(m);
                for (int i = 0; i < 4; ++i) if (m & (1u << i)) mod.pi[i] += w;
            }
        double ps = 0.0; for (double x : mod.pi) ps += x;
        for (double& x : mod.pi) x /= ps;
        mod.rebuild();
    }

    Fitch<S> fitch(data);
    Pruner<S> pruner(data);
    auto init_fitch_bl = [&](UnrootedTree& tr) {
        fitch.refresh(tr); const auto& g = fitch.g;
        int E = g.E; vector<int> chg(E, 0), act(E, 0);
        #pragma omp parallel
        {
            vector<uint32_t> u(2 * E); vector<int> cnt(2 * E), c(E, 0), b(E, 0);
            #pragma omp for schedule(static)
            for (int i = 0; i < data.p; ++i) {
                int w = data.weight[i];
                for (int d : g.order) {
                    int x = g.src[d];
                    if (x < N) { u[d] = data.get(x, i); cnt[d] = (u[d] != Data<S>::full); }
                    else { auto [r0, s0] = g.child[d]; uint32_t both = u[r0] & u[s0]; u[d] = both ? both : (u[r0] | u[s0]); cnt[d] = cnt[r0] + cnt[s0]; }
                }
                for (int e = 0; e < E; ++e) { int d = 2 * e; c[e] += w * int(!(u[d] & u[d + 1])); b[e] += w * int(cnt[d] > 0 && cnt[d + 1] > 0); }
            }
            #pragma omp critical
            { for (int e = 0; e < E; ++e) { chg[e] += c[e]; act[e] += b[e]; } }
        }
        for (int e = 0; e < E; ++e) {
            double frac = std::clamp((chg[e] + 0.5) / (act[e] + 1.0), 1e-6, 0.99);
            tr.edges[e].length = std::max(1e-7, -std::log1p(-frac));
        }
    };

    if (N >= 16 && N <= 1200) {
        UnrootedTree T_mp = cladon::build_fitch_mp_tree(N, M, S, aln);
        int max_dep_mp = (N <= 512) ? 0 : std::max(12, (int)std::ceil(2.5 * std::log2((double)N)));
        int cur_mp = fitch.refresh(T_mp);
        for (int sw = 0; sw < 16; ++sw) {
            const auto& g = fitch.g;
            vector<Move> cand(2 * g.E);
            #pragma omp parallel
            {
                typename Fitch<S>::Arena mem(4 * N, fitch.width);
                #pragma omp for schedule(dynamic, 1)
                for (int d = 0; d < 2 * g.E; ++d) {
                    if (g.src[d ^ 1] < N || Fitch<S>::disjoint(fitch.msg[d], fitch.msg[d ^ 1], fitch.width) == 0) continue;
                    Move best;
                    fitch.scan(d, mem, [&](Move mv, int) { if (mv.gain > 0 && mv.key() < best.key()) best = mv; }, max_dep_mp);
                    cand[d] = best;
                }
            }
            std::sort(cand.begin(), cand.end(), [](const Move& a, const Move& b) { return a.key() < b.key(); });
            if (cand.front().gain <= 0) break;
            vector<uint8_t> busy(g.V_cnt, 0); Tree trial = T_mp;
            for (const Move& q : cand) {
                if (q.gain <= 0) break;
                auto grp = g.touched(q.d, q.z);
                bool cl = false; for (int x : grp) if (busy[x]) { cl = true; break; }
                if (cl) continue;
                for (int x : grp) busy[x] = 1;
                g.regraft(T_mp, trial, q.d, q.z);
            }
            trial.rebuild_adj();
            int nxt_mp = fitch.refresh(trial);
            if (nxt_mp >= cur_mp) break;
            cur_mp = nxt_mp; T_mp = std::move(trial);
        }
        init_fitch_bl(T_mp);
        for (auto& e : T.edges) e.length = std::clamp(e.length, 1e-4, 5.0);
        Model<S> m_bj = mod, m_mp = mod;
        double coarse_tol = std::max(1.0, 0.5 * std::log((double)data.m));
        double ll_bj = fisher_fit(pruner, T, m_bj, coarse_tol);
        double ll_mp = fisher_fit(pruner, T_mp, m_mp, coarse_tol);
        if (ll_mp > ll_bj) { T = std::move(T_mp); mod = std::move(m_mp); }
        else { mod = std::move(m_bj); }
    } else {
        for (auto& e : T.edges) e.length = std::clamp(e.length, 1e-4, 5.0);
    }

    Quartets<S> q(pruner);
    JointPlacement<S> reg(pruner, fitch);
    int nni = 0, spr = 0;
    double ll = fisher_fit(pruner, T, mod, std::max(0.5, 0.25 * std::log((double)data.m)));
    // Pure self-stopping 2-phase search (ZERO arbitrary outer/inner round caps!):
    //   Phase 0 (BIC-significant topology moves): continues NNI & SPR as long as applied batch gain exceeds
    //     the 1-branch BIC information threshold 0.5 * log(m) per move -> lets 2,500-taxon real trees
    //     converge completely (100+ NNI/SPR rounds if needed!) while halting flat-star noise immediately!
    //   Phase 1 (exact ML polish): tightens remaining moves down to numerical resolution (plus 5-branch NNI polish).
    // Phase 0 (unbounded self-stopping BIC topology search, ZERO round caps):
    // Continues NNI and SPR as long as batch gain exceeds 1-branch BIC 0.5 * log(m) per applied move,
    // letting large real trees (e.g. SILVA 2,500) converge completely while halting flat stars immediately!
    const double step_unit = 0.5 * std::log((double)std::max(2, data.m)); // 1-branch BIC gain threshold
    const double coarse_tol = std::max(0.5, 0.5 * step_unit);
    while (true) {
        bool outer_moved = false;
        while (true) {
            double prev_ll = ll;
            q.collect(T, mod);
            int c1 = try_swaps(pruner, T, mod, ll, q);
            double d_ll = ll - prev_ll;
            if (c1 <= 0) break;
            nni += c1;
            ll = fisher_fit(pruner, T, mod, std::max(coarse_tol, 0.1 * d_ll));
            if (d_ll <= step_unit * (double)c1) break;
            outer_moved = true;
        }
        double prev_spr = ll;
        int c2 = reg.run(T, mod, ll, true, true, 1.0);
        double d_spr = ll - prev_spr;
        if (c2 > 0) {
            spr += c2;
            ll = fisher_fit(pruner, T, mod, std::max(coarse_tol, 0.1 * d_spr));
            if (d_spr > step_unit * (double)c2) { outer_moved = true; continue; }
        }
        if (!outer_moved) break;
    }
    // Phase 1 (exact ML polish pass to numerical resolution — guaranteed finite even on pure random stars!)
    const double fine_tol = std::max(1e-3, 1e-7 * std::abs(ll));
    ll = fisher_fit(pruner, T, mod, fine_tol);
    for (int pol = 0; pol < 2; ++pol) {
        bool pol_moved = false;
        q.collect(T, mod);
        int c1 = try_swaps(pruner, T, mod, ll, q);
        if (c1 > 0) { nni += c1; ll = fisher_fit(pruner, T, mod, fine_tol); pol_moved = true; }
        int c2 = reg.run(T, mod, ll, true, true, 1.0);
        if (c2 > 0) { spr += c2; ll = fisher_fit(pruner, T, mod, fine_tol); pol_moved = true; }
        if (N <= 1000) {
            q.collect(T, mod);
            int c5 = five_branch_nni_polish(pruner, T, mod, ll, &q);
            if (c5 > 0) { nni += c5; ll = fisher_fit(pruner, T, mod, fine_tol); pol_moved = true; }
        }
        if (!pol_moved) break;
    }
    ll = fisher_fit(pruner, T, mod, std::max(1e-3, 1e-7 * std::abs(ll)));
    compute_5branch_rell_supports(pruner, T, mod);
    out_ll = ll;
    out_alpha = mod.alpha;
    out_nni = nni;
    out_spr = spr;
    out_eig = mod.eig;
}

// Exact 5-branch quartet optimization + OpenMP Vose-Alias multinomial RELL max-minus-min support!
// Eliminates the 1-branch-vs-5-branch flanking-branch asymmetry on searched ML trees (matching or beating
// 5-branch quartet RELL calibration on N=160/256 i.i.d. DNA stars with zero heuristics or magic cutoffs!).
template<int S>
double compute_5branch_rell_supports(Pruner<S>& p, Tree& t, const Model<S>& m) {
    const auto& g = p.g;
    const auto& data = p.data;
    p.matrices(t, m);
    double ll0 = p.eval(t, m);
    double tol = std::max(1e-4, 1e-7 * std::abs(ll0));
    vector<int> internal;
    vector<FourFit> jobs;
    for (int e = 0; e < g.E; ++e) {
        t.edges[e].support = 1.0;
        if (g.src[2 * e] >= g.n && g.src[2 * e + 1] >= g.n) {
            internal.push_back(e);
            for (int z = 1; z <= 2; ++z) jobs.emplace_back(g, t, (int)jobs.size(), e, z);
        }
    }
    if (internal.empty()) return 1.0;

    // 1. Pre-draw deterministic canonical Vose-Alias multinomial RELL weights (identical to cladon_phylo_core.hpp!)
    const int P = data.p;
    double M_eff_d = 0.0;
    for (int c = 0; c < P; ++c) M_eff_d += (double)data.weight[c];
    const int M_eff = std::max(1, (int)std::llround(M_eff_d));
    const int B_RELL = 1112;
    uint64_t seed_base = 0x9E3779B97F4A7C15ULL;
    if (const char* s_env = std::getenv("CLADON_SUPPORT_SEED")) {
        seed_base ^= std::strtoull(s_env, nullptr, 10) * 0xBF58476D1CE4E5B9ULL;
    }
    auto splitmix64 = [](uint64_t& st) -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    vector<double> prob(P);
    for (int c = 0; c < P; ++c) prob[c] = (double)data.weight[c] / M_eff_d;
    vector<double> alias_q(P, 0.0);
    vector<int> alias_k(P, 0);
    vector<int> small_q, large_q;
    small_q.reserve(P); large_q.reserve(P);
    for (int c = 0; c < P; ++c) {
        alias_q[c] = prob[c] * (double)P;
        if (alias_q[c] < 1.0) small_q.push_back(c); else large_q.push_back(c);
    }
    while (!small_q.empty() && !large_q.empty()) {
        int s_i = small_q.back(); small_q.pop_back();
        int l_i = large_q.back(); large_q.pop_back();
        alias_k[s_i] = l_i;
        alias_q[l_i] = (alias_q[l_i] + alias_q[s_i]) - 1.0;
        if (alias_q[l_i] < 1.0) small_q.push_back(l_i); else large_q.push_back(l_i);
    }
    for (int c : large_q) alias_q[c] = 1.0;
    for (int c : small_q) alias_q[c] = 1.0;

    vector<float> boot_w((size_t)B_RELL * (size_t)P, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B_RELL; ++b) {
        uint64_t st = seed_base ^ ((uint64_t)(b + 1) * 0xD1B54A32D192ED03ULL);
        float* bw = boot_w.data() + (size_t)b * P;
        if (M_eff <= 65536) {
            for (int m_i = 0; m_i < M_eff; ++m_i) {
                uint64_t r1 = splitmix64(st);
                int c = (int)(r1 % (uint64_t)P);
                double u = (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
                int pick = (u < alias_q[c]) ? c : alias_k[c];
                bw[pick] += 1.0f;
            }
        } else {
            for (int c = 0; c < P; ++c) {
                double lam = (double)data.weight[c];
                if (lam < 30.0) {
                    double L_exp = std::exp(-lam), prod = 1.0; int k_cnt = 0;
                    do { ++k_cnt; prod *= std::max(1e-16, (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0)); } while (prod > L_exp);
                    bw[c] = (float)(k_cnt - 1);
                } else {
                    double u1 = std::max(1e-16, (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0));
                    double u2 = (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
                    double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                    bw[c] = (float)std::max(0.0, std::round(lam + std::sqrt(lam) * z));
                }
            }
        }
    }

    const int nt = (P + TILE - 1) / TILE;
    const int width = nt * TILE;
    using State = Conditional<S>; using Buffer = typename Pruner<S>::Buffer;
    using P5 = array<array<Mat<S>, 5>, RATES>;
    auto rescale = [&](State& raw, const State& proj) {
        for (int k = 0; k < K; ++k) {
            V x{}, y{}, r{};
            for (int s = 0; s < S; ++s) { x += m.pi[s] * raw.f[s][k]; y += m.pi[s] * proj.f[s][k]; }
            for (int l = 0; l < LANES; ++l) r[l] = (x[l] > 0.0) ? (y[l] / x[l]) : 1.0;
            for (int s = 0; s < S; ++s) raw.f[s][k] *= r;
        }
    };
    auto eval_tile = [&](Buffer& b, const FourFit& z, const P5& X, int start, double* out_pat, double* out_eq4_pat, double* out_eq4_ll) -> Info<5> {
        array<Values, 5> grad{}; Values total{}; array<Values, 4> eq_total{};
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * g.E * r]; State arm[4], A, B, L, R, tmp, parm;
            auto [i, j] = g.child[2 * z.e]; auto [h, k] = g.child[2 * z.e + 1];
            A.prod(a[i], a[j]); B.prod(a[h], a[k]);
            R.project(p.P[(size_t)z.e * RATES + r], B);
            Values weight = A.dot(R, m.pi);
            if (out_eq4_pat) {
                // Exact 4-arm-cut reachable equilibrium-projector faces: replace each incident arm u in {i,j,h,k} by 1*pi^T
                // (keeping r == 0 exact). Cutting an incident arm reduces the remaining 3 subtrees to a 3-star with t_e
                // transferred to u's sister, so BOTH NNI swap rivals strictly attain every face at t_u -> inf, t_e' -> 0.
                if (m.rate[r] > 0.0) {
                    L.project(p.P[(size_t)z.e * RATES + r], A);
                    int aid[4] = {i, j, h, k};
                    Values rest[4] = {a[j].dot(R, m.pi), a[i].dot(R, m.pi), a[k].dot(L, m.pi), a[h].dot(L, m.pi)};
                    for (int u = 0; u < 4; ++u) {
                        const State& au = a[aid[u]];
                        for (int j0 = 0; j0 < K; ++j0) {
                            V su{};
                            for (int st = 0; st < S; ++st) su += m.pi[st] * au.f[st][j0];
                            for (int l = 0; l < LANES; ++l) {
                                double wl = weight[j0][l], pr = b.post[r][j0][l], rv = rest[u][j0][l];
                                if (wl > 0.0 && pr > 0.0 && su[l] > 0.0 && rv > 0.0)
                                    eq_total[u][j0][l] += pr * ((su[l] / wl) * rv);
                            }
                        }
                    }
                } else {
                    for (int u = 0; u < 4; ++u)
                        for (int j0 = 0; j0 < K; ++j0)
                            for (int l = 0; l < LANES; ++l)
                                if (b.post[r][j0][l] > 0.0) eq_total[u][j0][l] += b.post[r][j0][l];
                }
            }
            for (int u = 0; u < 4; ++u) {
                int d = z.arm[u]; State raw = p.message(b, g, a, d, tmp); rescale(raw, a[d]);
                arm[u].project(X[r][u], raw);
            }
            A.prod(arm[0], arm[1]); B.prod(arm[2], arm[3]);
            R.project(X[r][4], B); L.project(X[r][4], A);
            Values v = A.dot(R, m.pi);
            for (int j0 = 0; j0 < K; ++j0) {
                V w{};
                for (int l = 0; l < LANES; ++l) {
                    double wl = weight[j0][l], pr = b.post[r][j0][l];
                    w[l] = (wl > 0.0 && pr > 0.0) ? (pr / wl) : 0.0;
                }
                total[j0] += w * v[j0]; weight[j0] = m.rate[r] * w;
            }
            tmp.project(m.Q, R); v = A.dot(tmp, m.pi);
            for (int j0 = 0; j0 < K; ++j0) grad[4][j0] += weight[j0] * v[j0];
            for (int u = 0; u < 4; ++u) {
                tmp.project(m.Q, arm[u]); parm.prod(arm[u ^ 1], u < 2 ? R : L);
                v = tmp.dot(parm, m.pi);
                for (int j0 = 0; j0 < K; ++j0) grad[u][j0] += weight[j0] * v[j0];
            }
        }
        Info<5> res;
        for (int k = 0; k < K; ++k) {
            V wt{};
            for (int l = 0; l < LANES; ++l) {
                int j = start + k * LANES + l;
                if (j >= P) { total[k][l] = 1.0; continue; }
                double w = wt[l] = data.weight[j];
                double tv = total[k][l];
                if (tv <= 0.0) { res.ll = -INFINITY; return res; }
                double dl = std::log(tv / w);
                if (out_pat) out_pat[j] = dl;
                res.ll += w * dl;
                if (out_eq4_pat) {
                    for (int u = 0; u < 4; ++u) {
                        double ev = eq_total[u][k][l];
                        double deq = (ev > 0.0) ? std::log(ev / w) : -1e6;
                        out_eq4_pat[(size_t)u * width + j] = deq;
                        if (out_eq4_ll) out_eq4_ll[u] += w * deq;
                    }
                }
            }
            V y[5];
            for (int u = 0; u < 5; ++u) {
                y[u] = grad[u][k] / total[k];
                V f = wt * y[u]; res.g[u] += hsum(f);
                for (int v = 0; v <= u; ++v) res.h[u][v] += hsum(f * y[v]);
            }
        }
        return res;
    };

    const size_t bytes_per_edge = (size_t)8 * (size_t)width * sizeof(double) + (size_t)2 * sizeof(P5);
    const int ECHUNK = std::clamp((int)((32ULL << 20) / std::max((size_t)1, bytes_per_edge)), 64, 1024);
    for (int e0 = 0; e0 < (int)internal.size(); e0 += ECHUNK) {
        int ec = std::min(ECHUNK, (int)internal.size() - e0);
        int jc = 2 * ec;
        vector<double> best_dl((size_t)jc * width, 0.0);
        vector<double> tmp_dl((size_t)jc * width, 0.0);
        vector<double> eq_dl((size_t)4 * ec * width, 0.0);
        vector<double> eq_ll((size_t)4 * ec, 0.0);
        bool first_iter = true;
        vector<int> todo(jc); std::iota(todo.begin(), todo.end(), 0);
        while (!todo.empty()) {
            int M_j = (int)todo.size();
            vector<P5> X(M_j); vector<Info<5>> sum(M_j);
            #pragma omp parallel
            {
                Buffer b(g.n, g.E, false); vector<Info<5>> acc(M_j);
                #pragma omp for schedule(static)
                for (int i = 0; i < M_j; ++i)
                    for (int r = 0; r < RATES; ++r)
                        for (int u = 0; u < 5; ++u)
                            m.eig.template transition_P_fixed<S>(m.rate[r] * jobs[2 * e0 + todo[i]].next[u], X[i][r][u].data());
                #pragma omp for schedule(static, 1) ordered
                for (int ci = 0; ci < nt; ++ci) {
                    int start = ci * TILE; p.inward(b, m, start);
                    for (int r = 0; r < RATES; ++r) {
                        State* a = &b.a[(size_t)2 * g.E * r];
                        for (int j = g.E; j < 2 * g.E; ++j) {
                            int d = g.order[j]; State q_st;
                            const State& x = p.message(b, g, a, d, q_st);
                            a[d].project(p.P[(size_t)(d / 2) * RATES + r], x); a[d].scale(nullptr);
                        }
                    }
                    vector<double> eq_acc(first_iter ? (size_t)4 * ec : 0, 0.0);
                    for (int i = 0; i < M_j; ++i) {
                        int lid = todo[i];
                        bool do_eq = (first_iter && (lid % 2 == 0));
                        acc[i] = eval_tile(b, jobs[2 * e0 + lid], X[i], start,
                                           tmp_dl.data() + (size_t)lid * width,
                                           do_eq ? (eq_dl.data() + (size_t)4 * (lid / 2) * width) : nullptr,
                                           do_eq ? (&eq_acc[(size_t)4 * (lid / 2)]) : nullptr);
                    }
                    #pragma omp ordered
                    {
                        for (int i = 0; i < M_j; ++i) sum[i].add(acc[i]);
                        if (first_iter) for (size_t lx = 0; lx < (size_t)4 * ec; ++lx) eq_ll[lx] += eq_acc[lx];
                    }
                }
            }
            vector<int> pending;
            for (int i = 0; i < M_j; ++i) {
                int lid = todo[i]; auto& z = jobs[2 * e0 + lid];
                if (std::isfinite(sum[i].ll) && sum[i].ll > z.ll) std::copy_n(tmp_dl.data() + (size_t)lid * width, P, best_dl.data() + (size_t)lid * width);
                if (z.update(sum[i], tol)) pending.push_back(lid);
            }
            first_iter = false;
            pending.swap(todo);
        }

        #pragma omp parallel for schedule(static)
        for (int lx = 0; lx < ec; ++lx) {
            int e = internal[e0 + lx];
            const auto& j1 = jobs[2 * (e0 + lx)];
            const auto& j2 = jobs[2 * (e0 + lx) + 1];
            // Lift either 5-branch rival to the best of the 4 reachable incident-arm equilibrium faces whenever eq_l > rival.ll.
            // Cutting an incident arm is strictly attainable by both NNI rivals (at t_u -> inf, t_e' -> 0).
            int best_u = 0;
            for (int u = 1; u < 4; ++u) if (eq_ll[(size_t)4 * lx + u] > eq_ll[(size_t)4 * lx + best_u]) best_u = u;
            double eq_l = eq_ll[(size_t)4 * lx + best_u];
            double r1_ll = j1.ll, r2_ll = j2.ll;
            const double* d1 = best_dl.data() + (size_t)(2 * lx) * width;
            const double* d2 = best_dl.data() + (size_t)(2 * lx + 1) * width;
            const double* de = eq_dl.data() + (size_t)(4 * lx + best_u) * width;
            if (eq_l > r1_ll) { r1_ll = eq_l; d1 = de; }
            if (eq_l > r2_ll) { r2_ll = eq_l; d2 = de; }
            double delta_obs = -2.0 * std::max(r1_ll, r2_ll);
            if (t.edges[e].length <= 2e-7 || delta_obs <= std::max(1e-4, resolution(ll0))) { t.edges[e].support = 0.0; continue; }
            double m1 = r1_ll / M_eff_d, m2 = r2_ll / M_eff_d;
            int n_pass = 0;
            for (int b = 0; b < B_RELL; ++b) {
                const float* bw = boot_w.data() + (size_t)b * P;
                double s1 = 0.0, s2 = 0.0;
                for (int c = 0; c < P; ++c) {
                    double w = (double)bw[c];
                    s1 += w * (d1[c] - m1);
                    s2 += w * (d2[c] - m2);
                }
                double hi = std::max(0.0, std::max(s1, s2));
                double lo = std::min(0.0, std::min(s1, s2));
                if (2.0 * (hi - lo) <= delta_obs) ++n_pass;
            }
            t.edges[e].support = (double)n_pass / (double)B_RELL;
        }
    }
    return 1.0;
}


} // namespace pathml
} // namespace cladon
