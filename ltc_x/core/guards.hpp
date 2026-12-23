#pragma once

#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <atomic>
#include <stdexcept>
#include <string_view>
#include <cstring>

namespace ltc_x {

enum class GuardMode {
    HARD,
    SOFT,
    CLAMP
};

#ifndef LTCX_GUARDS_HARD
#ifndef LTCX_GUARDS_SOFT
#ifndef LTCX_GUARDS_CLAMP
#define LTCX_GUARDS_HARD
#endif
#endif
#endif

#if defined(LTCX_GUARDS_SOFT)
#define LTCX_GUARDS_MODE GuardMode::SOFT
#define LTCX_GUARDS_STR "SOFT"
#elif defined(LTCX_GUARDS_CLAMP)
#define LTCX_GUARDS_MODE GuardMode::CLAMP
#define LTCX_GUARDS_STR "CLAMP"
#else
#define LTCX_GUARDS_MODE GuardMode::HARD
#define LTCX_GUARDS_STR "HARD"
#endif

struct ViolationContext {
    const char* model;
    const char* variant;
    float dt;
    uint64_t step;
    int index;
    const char* signal;
    float value;
    float limit_low;
    float limit_high;
    uint32_t seed;
    const char* build_flags;
    const char* commit_hash;
};

inline std::string guard_mode_to_string(GuardMode mode) {
    switch (mode) {
        case GuardMode::HARD: return "HARD";
        case GuardMode::SOFT: return "SOFT";
        case GuardMode::CLAMP: return "CLAMP";
        default: return "UNKNOWN";
    }
}

extern uint64_t g_tau_clamps;
extern uint64_t g_alpha_clamps;
extern uint64_t g_state_clamps;
extern uint64_t g_nan_inf_violations;
extern uint64_t g_denom_violations;
extern uint64_t g_exp_clamps;

extern std::ofstream* g_log_stream;

void log_violation_global(const ViolationContext* ctx, GuardMode mode);

class StabilityLogger {
public:
    static StabilityLogger& instance() {
        static StabilityLogger inst;
        return inst;
    }

    void set_log_file(const std::string& path);

private:
    StabilityLogger() = default;
};

// Exception classes for HARD mode
class StabilityViolation : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class TauViolation : public StabilityViolation {
public:
    TauViolation(int i, float val, float low, float high)
        : StabilityViolation("TauViolation: index=" + std::to_string(i) + " val=" + std::to_string(val) + " range=[" + std::to_string(low) + "," + std::to_string(high) + "]") {}
};

class AlphaViolation : public StabilityViolation {
public:
    AlphaViolation(int i, float val)
        : StabilityViolation("AlphaViolation: index=" + std::to_string(i) + " val=" + std::to_string(val)) {}
};

class StateExplosion : public StabilityViolation {
public:
    StateExplosion(uint64_t step, float norm, float max_norm)
        : StabilityViolation("StateExplosion: step=" + std::to_string(step) + " norm=" + std::to_string(norm) + " limit=" + std::to_string(max_norm)) {}
};

class NumericsViolation : public StabilityViolation {
public:
    NumericsViolation(uint64_t step, int i, float val)
        : StabilityViolation("NumericsViolation: step=" + std::to_string(step) + " index=" + std::to_string(i) + " val=" + std::to_string(val)) {}
};

float validate_tau(float val, uint32_t i, const ViolationContext* ctx, GuardMode mode);
float validate_alpha(float val, uint32_t i, const ViolationContext* ctx, GuardMode mode);
void validate_state(float* x, uint32_t n, const ViolationContext* ctx, GuardMode mode);
float validate_divisor(float denom, uint32_t i, const ViolationContext* ctx, GuardMode mode);

} // namespace ltc_x