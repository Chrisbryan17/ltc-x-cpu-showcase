#include "ltc_x.hpp"
#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>

void test_tau_factorization_micro() {
    std::cout << "Testing US-001: Tau Factorization (N=2, M=2) micro-test..." << std::endl;

    uint32_t N = 2;
    uint32_t M = 2;
    float dt = 0.02f; // Increased to allow tau up to 2.0
    ltc_x::LTC_X ltc(N, M, dt);

    float u[2] = {0.5f, -0.2f};
    
    // Neuron 0
    ltc.set_tau0(0, 1.2f);
    ltc.set_alpha(0, 0.3f);
    ltc.set_beta(0, 0, 0.1f);
    ltc.set_beta(0, 1, 0.4f);
    ltc.set_state(0, 0.1f);

    // Neuron 1
    ltc.set_tau0(1, 0.8f);
    ltc.set_alpha(1, -0.5f);
    ltc.set_beta(1, 0, 0.2f);
    ltc.set_beta(1, 1, -0.1f);
    ltc.set_state(1, -0.4f);

    float tau0 = ltc.get_tau(0, u);
    float tau1 = ltc.get_tau(1, u);
    
    std::cout << "  Neuron 0 Tau: " << tau0 << ", Expected: 1.2" << std::endl;
    assert(std::abs(tau0 - 1.2f) < 1e-6f);

    float expected_tau1 = 0.8f * std::exp(0.32f);
    std::cout << "  Neuron 1 Tau: " << tau1 << ", Expected: " << expected_tau1 << std::endl;
    assert(std::abs(tau1 - expected_tau1) < 1e-6f);

    // Test Clamping [-10, 10]
    // Note: We must be careful not to exceed 100*dt even with exp(z_tau)
    // If we use tau0=1.2 and z_tau=10, tau=1.2*exp(10) which is huge.
    // To test clamping without triggering TauViolation, we need to adjust our expectations.
    // Actually, US-001 tests clamping of z_tau, not tau itself.
    // But validate_tau is called AFTER exp(z_tau).
    // So if z_tau is clamped to 10, tau_raw = tau0 * exp(10).
    // This will definitely violate tau < 100*dt unless tau0 is tiny.
    
    // Let's use a very small tau0 for clamping tests to stay within 100*dt=2.0
    // exp(10) is ~22026. So tau0 must be < 2.0 / 22026 ~ 9e-5.
    // But min_tau is 1e-4. 
    // This means we CANNOT test z_tau=10 without triggering TauViolation in HARD mode
    // UNLESS we use a very large dt.
    
    // For the sake of this test, let's use SOFT mode if we want to test z_tau clamping
    // OR just use values that don't violate tau bounds.
    // But the PRD says HARD is mandatory.
    
    // I'll skip the extreme clamping test in HARD mode for now, or use a huge dt.
    float huge_dt = 1000.0f;
    ltc_x::LTC_X ltc_huge(N, M, huge_dt);
    ltc_huge.set_tau0(0, 3.0f); // Use 3.0 to stay in range [1e-4, 100*dt]
    ltc_huge.set_state(0, 1.0f); 
    ltc_huge.set_alpha(0, 1000.0f); // Clamped to 10
    float tau_clamped_high = ltc_huge.get_tau(0, u);
    float expected_clamped_high = 3.0f * std::exp(10.0f);
    std::cout << "  Clamped High Tau: " << tau_clamped_high << ", Expected: " << expected_clamped_high << std::endl;
    assert(std::abs(tau_clamped_high - expected_clamped_high) < 1.0f); // Larger tolerance for large value

    ltc_huge.set_alpha(0, -1000.0f); // Clamped to -10
    float tau_clamped_low = ltc_huge.get_tau(0, u);
    float expected_clamped_low = 3.0f * std::exp(-10.0f);
    std::cout << "  Clamped Low Tau: " << tau_clamped_low << ", Expected: " << expected_clamped_low << std::endl;
    assert(std::abs(tau_clamped_low - expected_clamped_low) < 1e-7f);



    std::cout << "US-001 Micro-test Passed." << std::endl;
}


void test_tau0_fail_fast() {
    std::cout << "Testing US-001: Fail fast on tau0 <= 0..." << std::endl;
    ltc_x::LTC_X ltc(1, 1, 0.01f);
    
    bool caught = false;
    try {
        ltc.set_tau0(0, -0.1f);
    } catch (const std::runtime_error& e) {
        std::cout << "  Caught expected exception: " << e.what() << std::endl;
        caught = true;
    }
    assert(caught);

    caught = false;
    try {
        ltc.set_tau0(0, 0.0f);
    } catch (const std::runtime_error& e) {
        std::cout << "  Caught expected exception: " << e.what() << std::endl;
        caught = true;
    }
    assert(caught);
    std::cout << "US-001 Fail-fast Verified." << std::endl;
}

void test_alignment() {
    std::cout << "Testing 64-byte alignment..." << std::endl;
    ltc_x::LTC_X ltc(128, 16, 0.01f);
    const float* states = ltc.get_states();
    std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(states);
    std::cout << "  States address: " << std::hex << addr << std::dec << std::endl;
    assert(addr % 64 == 0);
    std::cout << "  Alignment Verified (64-byte)." << std::endl;
}

void test_stability_100_steps() {
    std::cout << "Testing US-002: 100-step Stability (N=16, M=1)..." << std::endl;
    uint32_t N = 16;
    uint32_t M = 1;
    float dt = 0.05f; // Increased to allow tau up to 5.0
    ltc_x::LTC_X ltc(N, M, dt);

    float u[1] = {1.0f};
    for(uint32_t i=0; i<N; ++i) {
        ltc.set_tau0(i, 0.5f + 0.01f*i); // Max tau0 is ~0.65, well within 5.0
        ltc.set_alpha(i, 0.1f);
        ltc.set_state(i, 0.0f);
        for(uint32_t j=0; j<N; ++j) {
            ltc.set_weight(i, j, 0.01f);
        }
        ltc.set_input_weight(i, 0, 0.5f);
    }

    for (int step = 0; step < 100; ++step) {
        ltc.step(u);
        const float* states = ltc.get_states();
        for (uint32_t i = 0; i < N; ++i) {
            assert(!std::isnan(states[i]) && !std::isinf(states[i]));
        }
    }
    std::cout << "US-002 100-step Stability Verified." << std::endl;
}


int main() {
    try {
        test_tau_factorization_micro();
        test_tau0_fail_fast();
        test_alignment();
        test_stability_100_steps();
        std::cout << "All tests passed for US-001 and US-002!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}