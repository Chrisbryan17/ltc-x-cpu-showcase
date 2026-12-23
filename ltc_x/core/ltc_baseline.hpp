#pragma once

#include "ltc_x/utils/aligned_allocator.hpp"
#include "guards.hpp"
#include <cstdint>
#include <vector>
#include <string>

namespace ltc_x {

/**
 * @brief Baseline LTC implementation following US-002 requirements.
 *
 * Uses Structure-of-Arrays (SoA) layout.
 */
class BaselineLTC {
public:
    BaselineLTC(uint32_t num_neurons, uint32_t num_inputs, float dt);
    ~BaselineLTC() = default;

    // Disable copy for safety with aligned memory
    BaselineLTC(const BaselineLTC&) = delete;
    BaselineLTC& operator=(const BaselineLTC&) = delete;

    /**
     * @brief Performs one integration step using explicit Euler.
     * x(t+1) = x(t) + dt * (-(1/tau)*x(t) + W*tanh(x(t)) + U*u(t))
     *
     * @param u Input vector of size num_inputs
     */
    void step(const float* u);
    void reset_state();

    // Accessors for testing
    const float* get_states() const { return x.data(); }
    void set_state(uint32_t i, float val) { x[i] = val; }
    void set_tau(uint32_t i, float val) { tau[i] = val; }
    void set_weight(uint32_t i, uint32_t j, float val) { W[i * num_neurons + j] = val; }
    void set_input_weight(uint32_t i, uint32_t k, float val) { U[i * num_inputs + k] = val; }

    // US-004: Stability tracking
    void set_seed(uint32_t s) { seed = s; }
    void set_variant(const char* v) { variant = v; }
    void set_build_flags(const char* f) { build_flags = f; }
    void set_commit_hash(const char* h) { commit_hash = h; }
    void set_guard_mode(GuardMode m) { guard_mode = m; }

private:
    uint32_t num_neurons;
    uint32_t num_inputs;
    float dt;
    
    uint64_t step_count{0};
    uint32_t seed{0};
    const char* variant{"baseline+std_tanh"};
    const char* build_flags{"-O3"};
    const char* commit_hash{"unknown"};
    GuardMode guard_mode{LTCX_GUARDS_MODE};

        using AlignedVec = std::vector<float, AlignedAllocator<float, 64>>;

    AlignedVec x;   // Neuron states
    AlignedVec tau; // Time constants
    AlignedVec W;   // Recurrent weights (N x N)
    AlignedVec U;   // Input weights (N x M)
    AlignedVec sigma_x; // Pre-allocated activation buffer
};

} // namespace ltc_x
