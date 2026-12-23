#include "guards.hpp"
#include <cstdio>
#include <chrono>
#include <cstring>
#include <iostream>

namespace ltc_x {

uint64_t g_tau_clamps{0};
uint64_t g_alpha_clamps{0};
uint64_t g_state_clamps{0};
uint64_t g_nan_inf_violations{0};
uint64_t g_denom_violations{0};
uint64_t g_exp_clamps{0};

std::ofstream* g_log_stream = nullptr;

void StabilityLogger::set_log_file(const std::string& path) {
    if (g_log_stream) {
        g_log_stream->close();
        delete g_log_stream;
    }
    g_log_stream = new std::ofstream(path, std::ios::app);
}

void log_violation_global(const ViolationContext* ctx, GuardMode mode) {
    auto now = std::chrono::system_clock::now();
    auto duration = now.time_since_epoch();
    auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
    
    const char* mode_str = (mode == GuardMode::HARD) ? "HARD" : 
                           (mode == GuardMode::SOFT) ? "SOFT" : "CLAMP";

    char buffer[1024];
    int len = snprintf(buffer, sizeof(buffer), 
        "%lld,%s,%s,%.6f,%llu,%d,%s,%.6f,%.6f,%.6f,%u,%s,%s\n",
        (long long)millis,
        ctx->model ? ctx->model : "NULL",
        ctx->variant ? ctx->variant : "NULL",
        ctx->dt,
        (unsigned long long)ctx->step,
        ctx->index,
        ctx->signal ? ctx->signal : "NULL",
        ctx->value,
        ctx->limit_low,
        ctx->limit_high,
        ctx->seed,
        ctx->build_flags ? ctx->build_flags : "NULL",
        ctx->commit_hash ? ctx->commit_hash : "NULL");
    
    if (len > 0) {
        fprintf(stderr, "[STABILITY %s] %s", mode_str, buffer);
        fflush(stderr);
        if (g_log_stream && g_log_stream->is_open()) {
            // snprintf reports the untruncated length; do not read past buffer.
            const int stored_len = len < static_cast<int>(sizeof(buffer))
                ? len : static_cast<int>(sizeof(buffer)) - 1;
            g_log_stream->write(buffer, stored_len);
            g_log_stream->flush();
        }
    }
    
    if (ctx->signal) {
        if (strcmp(ctx->signal, "TAU_BOUNDS") == 0) g_tau_clamps++;
        else if (strcmp(ctx->signal, "ALPHA_BOUNDS") == 0) g_alpha_clamps++;
        else if (strcmp(ctx->signal, "X_INF_NORM") == 0) g_state_clamps++;
        else if (strcmp(ctx->signal, "NAN_INF") == 0) g_nan_inf_violations++;
        else if (strcmp(ctx->signal, "DENOM_INVALID") == 0) g_denom_violations++;
        else if (strcmp(ctx->signal, "EXP_CLAMP") == 0) g_exp_clamps++;
    }
}

float validate_tau(float val, uint32_t i, const ViolationContext* ctx, GuardMode mode) {
    float min_val = 1e-4f;
    float max_val = 100.0f * ctx->dt;
    if (val < min_val || val > max_val || !std::isfinite(val)) {
        ViolationContext updated_ctx = *ctx;
        updated_ctx.index = i;
        updated_ctx.signal = (std::isfinite(val)) ? "TAU_BOUNDS" : "NAN_INF";
        updated_ctx.value = val;
        updated_ctx.limit_low = min_val;
        updated_ctx.limit_high = max_val;
        
        log_violation_global(&updated_ctx, mode);
        
        if (mode == GuardMode::HARD) {
            if (!std::isfinite(val)) throw NumericsViolation(ctx->step, i, val);
            throw TauViolation(i, val, min_val, max_val);
        } else if (mode == GuardMode::CLAMP) {
            float clamped = val;
            if (std::isnan(val)) clamped = min_val;
            else if (val < min_val) clamped = min_val;
            else if (val > max_val) clamped = max_val;
            return clamped;
        }
    }
    return val;
}

float validate_alpha(float val, uint32_t i, const ViolationContext* ctx, GuardMode mode) {
    float min_val = 0.0f;
    float max_val = 1.0f - 1e-6f;
    if (val <= min_val || val > max_val || !std::isfinite(val)) {
        ViolationContext updated_ctx = *ctx;
        updated_ctx.index = i;
        updated_ctx.signal = (std::isfinite(val)) ? "ALPHA_BOUNDS" : "NAN_INF";
        updated_ctx.value = val;
        updated_ctx.limit_low = min_val;
        updated_ctx.limit_high = max_val;
        
        log_violation_global(&updated_ctx, mode);
        
        if (mode == GuardMode::HARD) {
            if (!std::isfinite(val)) throw NumericsViolation(ctx->step, i, val);
            throw AlphaViolation(i, val);
        } else if (mode == GuardMode::CLAMP) {
            float clamped = val;
            if (std::isnan(val)) clamped = 0.5f;
            else if (val <= min_val) clamped = 1e-7f;
            else if (val > max_val) clamped = max_val;
            return clamped;
        }
    }
    return val;
}

void validate_state(float* x, uint32_t n, const ViolationContext* ctx, GuardMode mode) {
    float max_norm = 0.0f;
    int max_idx = -1;
    for (uint32_t i = 0; i < n; ++i) {
        float abs_x = std::abs(x[i]);
        if (!std::isfinite(x[i])) {
            ViolationContext updated_ctx = *ctx;
            updated_ctx.index = i;
            updated_ctx.signal = "NAN_INF";
            updated_ctx.value = x[i];
            updated_ctx.limit_low = -1e6f;
            updated_ctx.limit_high = 1e6f;
            log_violation_global(&updated_ctx, mode);
            if (mode == GuardMode::HARD) {
                throw NumericsViolation(ctx->step, i, x[i]);
            } else if (mode == GuardMode::CLAMP) {
                x[i] = 0.0f;
            }
        }
        if (abs_x > max_norm) {
            max_norm = abs_x;
            max_idx = i;
        }
    }

    float x_inf_max = 1e6f;
    if (max_norm > x_inf_max) {
        ViolationContext updated_ctx = *ctx;
        updated_ctx.index = max_idx;
        updated_ctx.signal = "X_INF_NORM";
        updated_ctx.value = max_norm;
        updated_ctx.limit_low = 0.0f;
        updated_ctx.limit_high = x_inf_max;
        
        log_violation_global(&updated_ctx, mode);
        
        if (mode == GuardMode::HARD) {
            throw StateExplosion(ctx->step, max_norm, x_inf_max);
        } else if (mode == GuardMode::CLAMP) {
            float scale = x_inf_max / max_norm;
            for (uint32_t i = 0; i < n; ++i) x[i] *= scale;
        }
    }
}

float validate_divisor(float denom, uint32_t i, const ViolationContext* ctx, GuardMode mode) {
    if (denom == 0.0f || !std::isfinite(denom)) {
        ViolationContext updated_ctx = *ctx;
        updated_ctx.index = i;
        updated_ctx.signal = "DENOM_INVALID";
        updated_ctx.value = denom;
        updated_ctx.limit_low = 1e-9f;
        updated_ctx.limit_high = 1e38f;
        
        log_violation_global(&updated_ctx, mode);
        
        if (mode == GuardMode::HARD) {
            throw NumericsViolation(ctx->step, i, denom);
        } else if (mode == GuardMode::CLAMP) {
            return 1e-9f;
        }
    }
    return denom;
}

} // namespace ltc_x