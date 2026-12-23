#include "ltc_x.hpp"
#include "guards.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <immintrin.h>
#include <iostream>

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

    /**
     * @brief Scalar reference for int8 dot product with int32 accumulation.
     */
    inline int32_t dot_product_int8_scalar(const int8_t* a, const int8_t* b, uint32_t n) {
        int32_t sum = 0;
        for (uint32_t i = 0; i < n; ++i) {
            sum += (int32_t)a[i] * (int32_t)b[i];
        }
        return sum;
    }

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
    /**
     * @brief NEON implementation of int8 dot product.
     */
    inline int32_t dot_product_int8_neon(const int8_t* a, const int8_t* b, uint32_t n) {
        int32x4_t sum_v = vdupq_n_s32(0);
        uint32_t i = 0;
        for (; i + 15 < n; i += 16) {
            int8x16_t va = vld1q_s8(a + i);
            int8x16_t vb = vld1q_s8(b + i);
            int16x8_t p1 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
            int16x8_t p2 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
            sum_v = vpadalq_s16(sum_v, p1);
            sum_v = vpadalq_s16(sum_v, p2);
        }
        int32_t total = vaddvq_s32(sum_v);
        for (; i < n; ++i) {
            total += (int32_t)a[i] * (int32_t)b[i];
        }
        return total;
    }
#endif

    /**
     * @brief Dispatcher for int8 dot product.
     */
    inline int32_t dot_product_int8(const int8_t* a, const int8_t* b, uint32_t n) {
#if defined(__aarch64__) || defined(_M_ARM64)
        return dot_product_int8_neon(a, b, n);
#else
        return dot_product_int8_scalar(a, b, n);
#endif
    }
}

LTC_X::LTC_X(uint32_t num_neurons, uint32_t num_inputs, float dt)
    : num_neurons(num_neurons), num_inputs(num_inputs), dt(dt) {
#ifdef RATIONAL_TANH
    use_rational_tanh = true;
#else
    use_rational_tanh = false;
#endif
    if (num_neurons == 0 || num_neurons > 4096 || num_inputs == 0 || num_inputs > 4096 || !std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Evaluation dimensions must be 1..4096; dt must be positive and finite");
    x.assign(num_neurons, 0.0f);
    tau0.assign(num_neurons, 1.0f); 
    alpha.assign(num_neurons, 0.0f);
    beta.assign(num_neurons * num_inputs, 0.0f);
    W.assign(num_neurons * num_neurons, 0.0f);
    U.assign(num_neurons * num_inputs, 0.0f);
#ifdef USE_INT8_QUANT
    W_q.assign(num_neurons * num_neurons, 0);
    U_q.assign(num_neurons * num_inputs, 0);
    scale_W.assign(num_neurons, 1.0f);
    scale_U.assign(num_neurons, 1.0f);
    sigma_q.assign(num_neurons, 0);
    u_q.assign(num_inputs, 0);
#endif
    sigma_x.assign(num_neurons, 0.0f);
    tau.assign(num_neurons, 1.0f);
}

#ifdef USE_INT8_QUANT
void LTC_X::quantize_current_weights() {
    for (uint32_t i = 0; i < num_neurons; ++i) {
        float max_abs = 0.0f;
        for (uint32_t j = 0; j < num_neurons; ++j) max_abs = std::max(max_abs, std::abs(W[i * num_neurons + j]));
        if (max_abs == 0.0f) {
            scale_W[i] = 1.0f;
            for (uint32_t j = 0; j < num_neurons; ++j) W_q[i * num_neurons + j] = 0;
        } else {
            scale_W[i] = max_abs / 127.0f;
            for (uint32_t j = 0; j < num_neurons; ++j) {
                float q = std::round(W[i * num_neurons + j] / scale_W[i]);
                W_q[i * num_neurons + j] = (int8_t)std::max(-127.0f, std::min(127.0f, q));
            }
        }
    }
    for (uint32_t i = 0; i < num_neurons; ++i) {
        float max_abs = 0.0f;
        for (uint32_t k = 0; k < num_inputs; ++k) max_abs = std::max(max_abs, std::abs(U[i * num_inputs + k]));
        if (max_abs == 0.0f) {
            scale_U[i] = 1.0f;
            for (uint32_t k = 0; k < num_inputs; ++k) U_q[i * num_inputs + k] = 0;
        } else {
            scale_U[i] = max_abs / 127.0f;
            for (uint32_t k = 0; k < num_inputs; ++k) {
                float q = std::round(U[i * num_inputs + k] / scale_U[i]);
                U_q[i * num_inputs + k] = (int8_t)std::max(-127.0f, std::min(127.0f, q));
            }
        }
    }
}
#endif

void LTC_X::reset_state() {
    std::fill(x.begin(), x.end(), 0.0f);
    step_count = 0;
}

void LTC_X::set_tau0(uint32_t i, float val) {
    tau0[i] = val;
}

float LTC_X::get_tau(uint32_t i, const float* u) const {
    ViolationContext ctx;
    ctx.model = "LTC_X"; ctx.variant = variant; ctx.dt = dt; ctx.step = step_count;
    ctx.seed = seed; ctx.build_flags = build_flags; ctx.commit_hash = commit_hash;
    float dot_beta_u = 0.0f;
    for(uint32_t k=0; k<num_inputs; ++k) dot_beta_u += beta[i * num_inputs + k] * u[k];
    float z_tau = alpha[i] * x[i] + dot_beta_u;
    if (z_tau > 10.0f) z_tau = 10.0f; if (z_tau < -10.0f) z_tau = -10.0f;
    float tau_raw = tau0[i] * std::exp(z_tau);
    return validate_tau(tau_raw, i, &ctx, guard_mode);
}

void LTC_X::step(const float* u) {
#ifdef USE_INT8_QUANT
    step_int8(u);
#else
    step_float32(u);
#endif
}

void LTC_X::step_float32(const float* u) {
    ViolationContext ctx;
    ctx.model = "LTC_X"; ctx.variant = variant; ctx.dt = dt; ctx.step = step_count;
    ctx.seed = seed; ctx.build_flags = build_flags; ctx.commit_hash = commit_hash;

    if (use_rational_tanh) {
        uint32_t j_idx = 0;
        __m256 v27 = _mm256_set1_ps(27.0f); __m256 v9 = _mm256_set1_ps(9.0f);
        for (; j_idx + 7 < num_neurons; j_idx += 8) {
            __m256 vx = _mm256_loadu_ps(&x[j_idx]);
            __m256 vx2 = _mm256_mul_ps(vx, vx);
            __m256 num = _mm256_mul_ps(vx, _mm256_add_ps(v27, vx2));
            __m256 den = _mm256_fmadd_ps(v9, vx2, v27);
            __m256 res = _mm256_div_ps(num, den);
            _mm256_storeu_ps(&sigma_x[j_idx], res);
        }
        for (; j_idx < num_neurons; ++j_idx) {
            float x_val = x[j_idx]; float x2 = x_val * x_val;
            sigma_x[j_idx] = x_val * (27.0f + x2) / (27.0f + 9.0f * x2);
        }
    } else {
        #pragma omp parallel for schedule(static, 32)
        for (int32_t j = 0; j < (int32_t)num_neurons; ++j) sigma_x[j] = std::tanh(x[j]);
    }

    #pragma omp parallel for schedule(static, 32)
    for (int32_t i = 0; i < (int32_t)num_neurons; ++i) {
        float dot_beta_u = 0.0f;
        for (uint32_t k = 0; k < num_inputs; ++k) dot_beta_u += beta[i * num_inputs + k] * u[k];
        float sum_input;
        if (num_inputs == 1) sum_input = U[i] * u[0];
        else sum_input = dot_product_avx2(&U[i * num_inputs], u, num_inputs);
        
        float z_tau = alpha[i] * x[i] + dot_beta_u;
        if (z_tau > 10.0f) z_tau = 10.0f; if (z_tau < -10.0f) z_tau = -10.0f;
        float tau_raw = tau0[i] * std::exp(z_tau);
        float current_tau = validate_tau(tau_raw, i, &ctx, guard_mode);
        tau[i] = current_tau; 

        float z_raw = -dt / current_tau;
        float z_exp = std::max(-80.0f, std::min(0.0f, z_raw));
        float alpha_v = std::exp(z_exp);
        validate_alpha(alpha_v, i, &ctx, guard_mode);

        float sum_recurrent = dot_product_avx2(&W[i * num_neurons], sigma_x.data(), num_neurons);
        float s_i = sum_recurrent + sum_input;
        float denom = 1.0f + dt / current_tau;
        denom = validate_divisor(denom, i, &ctx, guard_mode);
        x[i] = (x[i] + dt * s_i) / denom;
    }
    validate_state(x.data(), num_neurons, &ctx, guard_mode);
    step_count++;
}

#ifdef USE_INT8_QUANT
void LTC_X::step_int8(const float* u) {
    ViolationContext ctx;
    ctx.model = "LTC_X"; ctx.variant = variant; ctx.dt = dt; ctx.step = step_count;
    ctx.seed = seed; ctx.build_flags = build_flags; ctx.commit_hash = commit_hash;

    if (use_rational_tanh) {
        uint32_t j_idx = 0;
        __m256 v27 = _mm256_set1_ps(27.0f); __m256 v9 = _mm256_set1_ps(9.0f);
        for (; j_idx + 7 < num_neurons; j_idx += 8) {
            __m256 vx = _mm256_loadu_ps(&x[j_idx]);
            __m256 vx2 = _mm256_mul_ps(vx, vx);
            __m256 num = _mm256_mul_ps(vx, _mm256_add_ps(v27, vx2));
            __m256 den = _mm256_fmadd_ps(v9, vx2, v27);
            __m256 res = _mm256_div_ps(num, den);
            _mm256_storeu_ps(&sigma_x[j_idx], res);
        }
        for (; j_idx < num_neurons; ++j_idx) {
            float x_val = x[j_idx]; float x2 = x_val * x_val;
            sigma_x[j_idx] = x_val * (27.0f + x2) / (27.0f + 9.0f * x2);
        }
    } else {
        #pragma omp parallel for schedule(static, 32)
        for (int32_t j = 0; j < (int32_t)num_neurons; ++j) sigma_x[j] = std::tanh(x[j]);
    }

    #pragma omp parallel for schedule(static, 32)
    for (int32_t j = 0; j < (int32_t)num_neurons; ++j) {
        float q_val = std::round(sigma_x[j] * 127.0f);
        sigma_q[j] = (int8_t)std::max(-127.0f, std::min(127.0f, q_val));
    }
    
    std::vector<int8_t> u_q_local(num_inputs);
    for (uint32_t k = 0; k < num_inputs; ++k) {
        float q_val = std::round(u[k] * 127.0f);
        u_q_local[k] = (int8_t)std::max(-127.0f, std::min(127.0f, q_val));
    }

    #pragma omp parallel for schedule(static, 32)
    for (int32_t i = 0; i < (int32_t)num_neurons; ++i) {
        float dot_beta_u = 0.0f;
        for (uint32_t k = 0; k < num_inputs; ++k) dot_beta_u += beta[i * num_inputs + k] * u[k];
        
        float sum_input;
        if (num_inputs == 1) {
            int32_t sum_input_q = (int32_t)U_q[i] * (int32_t)u_q_local[0];
            sum_input = (float)sum_input_q * scale_U[i] / 127.0f;
        } else {
            int32_t sum_input_q = dot_product_int8(&U_q[i * num_inputs], u_q_local.data(), num_inputs);
            sum_input = (float)sum_input_q * scale_U[i] / 127.0f;
        }
        
        int32_t sum_recurrent_q = dot_product_int8(&W_q[i * num_neurons], sigma_q.data(), num_neurons);
        float sum_recurrent = (float)sum_recurrent_q * scale_W[i] / 127.0f;
        float s_i = sum_recurrent + sum_input;
        
        float z_tau = alpha[i] * x[i] + dot_beta_u;
        if (z_tau > 10.0f) z_tau = 10.0f; if (z_tau < -10.0f) z_tau = -10.0f;
        float tau_raw = tau0[i] * std::exp(z_tau);
        float current_tau = validate_tau(tau_raw, i, &ctx, guard_mode);
        tau[i] = current_tau; 

        float denom = 1.0f + dt / current_tau;
        denom = validate_divisor(denom, i, &ctx, guard_mode);
        x[i] = (x[i] + dt * s_i) / denom;
    }
    validate_state(x.data(), num_neurons, &ctx, guard_mode);
    step_count++;
}
#endif

} // namespace ltc_x