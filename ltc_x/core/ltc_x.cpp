#include "ltc_x.hpp"
#include "guards.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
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

LTC_X::LTC_X(uint32_t num_neurons, uint32_t num_inputs, float dt)
    : num_neurons(num_neurons), num_inputs(num_inputs), dt(dt) {
    x.assign(num_neurons, 0.0f);
    tau0.assign(num_neurons, 1.0f); 
    alpha.assign(num_neurons, 0.0f);
    beta.assign(num_neurons * num_inputs, 0.0f);
    W.assign(num_neurons * num_neurons, 0.0f);
    U.assign(num_neurons * num_inputs, 0.0f);
    sigma_x.assign(num_neurons, 0.0f);
    tau.assign(num_neurons, 1.0f);
}

void LTC_X::reset_state() {
    std::fill(x.begin(), x.end(), 0.0f);
    step_count = 0;
}

void LTC_X::set_tau0(uint32_t i, float val) {
    if (val <= 0.0f) {
        throw std::runtime_error("LTC_X Error: tau0[" + std::to_string(i) + "] must be > 0. Got " + std::to_string(val));
    }
    tau0[i] = val;
}

float LTC_X::get_tau(uint32_t i, const float* u) const {
    ViolationContext ctx;
    ctx.model = "LTC_X";
    ctx.variant = variant;
    ctx.dt = dt;
    ctx.step = step_count;
    ctx.seed = seed;
    ctx.build_flags = build_flags;
    ctx.commit_hash = commit_hash;

    float dot_beta_u = dot_product_avx2(&beta[i * num_inputs], u, num_inputs);
    
    float z_tau = alpha[i] * x[i] + dot_beta_u;
    
    // US-001: Clamp z_tau with strict bounds exactly [-10.0f, +10.0f]
    if (z_tau > 10.0f) z_tau = 10.0f;
    if (z_tau < -10.0f) z_tau = -10.0f;

    float tau_raw = tau0[i] * std::exp(z_tau);
    
    return validate_tau(tau_raw, i, &ctx, guard_mode);
}

void LTC_X::step(const float* u) {
    ViolationContext ctx;
    ctx.model = "LTC_X";
    ctx.variant = variant;
    ctx.dt = dt;
    ctx.step = step_count;
    ctx.seed = seed;
    ctx.build_flags = build_flags;
    ctx.commit_hash = commit_hash;

    // 1. Compute sigma_x[j] for all j (US-002)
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
    for (uint32_t j = 0; j < num_neurons; ++j) {
        sigma_x[j] = std::tanh(x[j]);
    }
#endif

    // 2. Fused Compute tau[i] and Update state x[i] (US-001, US-002)
    #pragma omp parallel for schedule(static, 32)
    for (uint32_t i = 0; i < num_neurons; ++i) {
        float dot_beta_u;
        float sum_input;

        if (num_inputs == 1) {
            dot_beta_u = beta[i] * u[0];
            sum_input = U[i] * u[0];
        } else {
            dot_beta_u = dot_product_avx2(&beta[i * num_inputs], u, num_inputs);
            sum_input = dot_product_avx2(&U[i * num_inputs], u, num_inputs);
        }
        
        float z_tau = alpha[i] * x[i] + dot_beta_u;
        
        // Clamp z_tau [-10, 10]
        if (z_tau > 10.0f) z_tau = 10.0f;
        if (z_tau < -10.0f) z_tau = -10.0f;
        
        float tau_raw = tau0[i] * std::exp(z_tau);
        float current_tau = validate_tau(tau_raw, i, &ctx, guard_mode);
        tau[i] = current_tau; // Store for transparency if needed

        // US-002 Invariant: alpha contractivity
        float z_raw = -dt / current_tau;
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

        // Recurrent sum
        float sum_recurrent = dot_product_avx2(&W[i * num_neurons], sigma_x.data(), num_neurons);
        
        float s_i = sum_recurrent + sum_input;
        
        // x_next[i] = (x[i] + dt*s[i]) / (1 + dt/tau[i])
        float denom = 1.0f + dt / current_tau;
        denom = validate_divisor(denom, i, &ctx, guard_mode);
        x[i] = (x[i] + dt * s_i) / denom;
    }

    // 4. Validate state boundedness (US-002)
    validate_state(x.data(), num_neurons, &ctx, guard_mode);

    step_count++;
}

} // namespace ltc_x