#pragma once

#include "ltc_x/utils/aligned_allocator.hpp"
#include "guards.hpp"
#include <cstdint>
#include <vector>

namespace ltc_x {

/**
 * @brief LTC-X implementation with factorized Tau and semi-implicit integrator.
 * 
 * US-001: Time-Constant (Tau) Factorization
 * US-002: Semi-Implicit State Update
 * US-003: Rational Activation Approximation (Optional)
 */
class LTC_X {
public:
    LTC_X(uint32_t num_neurons, uint32_t num_inputs, float dt);
    ~LTC_X() = default;

    // Disable copy for safety with aligned memory
    LTC_X(const LTC_X&) = delete;
    LTC_X& operator=(const LTC_X&) = delete;

    /**
     * @brief Performs one integration step.
     * US-001: Factorized Tau
     * US-002: Semi-Implicit State Update
     * 
     * @param u Input vector of size num_inputs
     */
    void step(const float* u);
    void step_float32(const float* u);
#ifdef USE_INT8_QUANT
    void step_int8(const float* u);
#endif
    void reset_state();

    // Accessors
    const float* get_states() const { return x.data(); }
    void set_state(uint32_t i, float val) { x[i] = val; }
    
    // US-001 parameters
    void set_tau0(uint32_t i, float val);
    void set_alpha(uint32_t i, float val) { alpha[i] = val; }
    void set_beta(uint32_t i, uint32_t k, float val) { beta[i * num_inputs + k] = val; }

    // US-002 parameters
    void set_weight(uint32_t i, uint32_t j, float val) { W[i * num_neurons + j] = val; }
    void set_input_weight(uint32_t i, uint32_t k, float val) { U[i * num_inputs + k] = val; }

#ifdef USE_INT8_QUANT
    /**
     * @brief Quantizes current float weights into internal int8 buffers.
     * US-001: Deterministic row-wise quantization.
     */
    void quantize_current_weights();
#endif

    // US-004: Stability tracking
    void set_seed(uint32_t s) { seed = s; }
    void set_variant(const char* v) { variant = v; }
    void set_build_flags(const char* f) { build_flags = f; }
    void set_commit_hash(const char* h) { commit_hash = h; }
    void set_guard_mode(GuardMode m) { guard_mode = m; }
    void set_use_rational_tanh(bool val) { use_rational_tanh = val; }

    // For verification
    float get_tau(uint32_t i, const float* u) const;

private:
    uint32_t num_neurons;
    uint32_t num_inputs;
    float dt;
    bool use_rational_tanh{false};
    
    uint64_t step_count{0};
    uint32_t seed{0};
    const char* variant{"ltc_x+std_tanh"};
    const char* build_flags{"-O3"};
    const char* commit_hash{"unknown"};
    GuardMode guard_mode{LTCX_GUARDS_MODE};

    using AlignedVec = std::vector<float, AlignedAllocator<float, 64>>;

    AlignedVec x;      // Neuron states (N)
    AlignedVec tau0;   // Base time constants (N)
    AlignedVec alpha;  // State dependency for tau (N)
    AlignedVec beta;   // Input dependency for tau (N x M)
    
    AlignedVec W;      // Recurrent weights (N x N)
    AlignedVec U;      // Input weights (N x M)
    
#ifdef USE_INT8_QUANT
    using AlignedVecInt8 = std::vector<int8_t, AlignedAllocator<int8_t, 64>>;
    AlignedVecInt8 W_q;
    AlignedVecInt8 U_q;
    AlignedVec scale_W;
    AlignedVec scale_U;
    AlignedVecInt8 sigma_q;
    AlignedVecInt8 u_q;
#endif

    AlignedVec sigma_x; // Pre-allocated activation buffer (N)
    AlignedVec tau;     // Pre-allocated tau buffer (N)
};

} // namespace ltc_x