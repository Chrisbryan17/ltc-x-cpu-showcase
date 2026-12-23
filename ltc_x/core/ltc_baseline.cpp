#include "ltc_baseline.hpp"
#include "guards.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
#include <immintrin.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ltc_x {

namespace {
    /**
     * @brief Optimized dot product using AVX2 and FMA.
     */
    inline float dot_product_avx2(const float* a, const float* b, uint32_t n) {
        __m256 sum = _mm256_setzero_ps();
        uint32_t i = 0;
        for (; i + 7 < n; i += 8) {
            __m256 va = _mm256_loadu_ps(a + i);
            __m256 vb = _mm256_loadu_ps(b + i);
            sum = _mm256_fmadd_ps(va, vb, sum);
        }
        
        // Horizontal sum of __m256
        __m128 vlow = _mm256_castps256_ps128(sum);
        __m128 vhigh = _mm256_extractf128_ps(sum, 1);
        __m128 vsum = _mm_add_ps(vlow, vhigh);
        vsum = _mm_add_ps(vsum, _mm_movehl_ps(vsum, vsum));
        vsum = _mm_add_ss(vsum, _mm_shuffle_ps(vsum, vsum, 1));
        float total = _mm_cvtss_f32(vsum);
        
        // Tail loop
        for (; i < n; ++i) {
            total += a[i] * b[i];
        }
        return total;
    }
}

BaselineLTC::BaselineLTC(uint32_t num_neurons, uint32_t num_inputs, float dt)
    : num_neurons(num_neurons), num_inputs(num_inputs), dt(dt) {
    x.assign(num_neurons, 0.0f);
    tau.assign(num_neurons, 1.0f);
    W.assign(num_neurons * num_neurons, 0.0f);
    U.assign(num_neurons * num_inputs, 0.0f);
    sigma_x.assign(num_neurons, 0.0f);
}

void BaselineLTC::reset_state() {
    std::fill(x.begin(), x.end(), 0.0f);
    step_count = 0;
}

void BaselineLTC::step(const float* u) {
    ViolationContext ctx;
    ctx.model = "BaselineLTC";
    ctx.variant = variant;
    ctx.dt = dt;
    ctx.step = step_count;
    ctx.seed = seed;
    ctx.build_flags = build_flags;
    ctx.commit_hash = commit_hash;

    // 1. Pre-calculate activation for all neurons (SoA benefit)
#ifdef RATIONAL_TANH
    uint32_t j_idx = 0;
    __m256 v27 = _mm256_set1_ps(27.0f);
    __m256 v9 = _mm256_set1_ps(9.0f);
    for (; j_idx + 7 < num_neurons; j_idx += 8) {
        __m256 vx = _mm256_loadu_ps(&x[j_idx]);
        __m256 vx2 = _mm256_mul_ps(vx, vx);
        __m256 num = _mm256_mul_ps(vx, _mm256_add_ps(v27, vx2));
        __m256 den = _mm256_fmadd_ps(v9, vx2, v27);
        __m256 res = _mm256_div_ps(num, den);
        _mm256_storeu_ps(&sigma_x[j_idx], res);
    }
    for (; j_idx < num_neurons; ++j_idx) {
        float x_val = x[j_idx];
        float x2 = x_val * x_val;
        sigma_x[j_idx] = x_val * (27.0f + x2) / (27.0f + 9.0f * x2);
    }
#else
    #pragma omp parallel for schedule(static, 32)
    for (uint32_t i = 0; i < num_neurons; ++i) {
        sigma_x[i] = std::tanh(x[i]);
    }
#endif

    // 2. Compute derivative and update state for each neuron
    #pragma omp parallel for schedule(static, 32)
    for (uint32_t i = 0; i < num_neurons; ++i) {
        float sum_recurrent = dot_product_avx2(&W[i * num_neurons], sigma_x.data(), num_neurons);
        float sum_input = dot_product_avx2(&U[i * num_inputs], u, num_inputs);

        // US-002: Invariant check for tau
        float current_tau = validate_tau(tau[i], i, &ctx, guard_mode);

        // US-002: Invariant check for alpha
        float z_raw = -dt / current_tau;
        // US-003: exp safety rule
        float z_exp = std::max(-80.0f, std::min(0.0f, z_raw));
        if (z_exp != z_raw) {
            ViolationContext exp_ctx = ctx;
            exp_ctx.index = i;
            exp_ctx.signal = "EXP_CLAMP";
            exp_ctx.value = z_raw;
            exp_ctx.limit_low = -80.0f;
            exp_ctx.limit_high = 0.0f;
            log_violation_global(&exp_ctx, guard_mode);
        }
        float alpha_v = std::exp(z_exp);
        validate_alpha(alpha_v, i, &ctx, guard_mode);

        // LTC ODE: dx/dt = -(1/tau)*x + sum(W*sigma(x)) + sum(U*u)
        float denom_tau = validate_divisor(current_tau, i, &ctx, guard_mode);
        float dx_dt = -(1.0f / denom_tau) * x[i] + sum_recurrent + sum_input;

        // Explicit Euler: x(t+1) = x(t) + dt * dx(t)
        x[i] += dt * dx_dt;
    }

    // 3. Validate state boundedness (US-002)
    validate_state(x.data(), num_neurons, &ctx, guard_mode);

    step_count++;
}

} // namespace ltc_x
