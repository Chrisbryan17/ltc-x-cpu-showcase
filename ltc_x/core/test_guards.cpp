#include "ltc_x.hpp"
#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstring>

using namespace ltc_x;

void clean_log() {
    if (g_log_stream) {
        g_log_stream->close();
        delete g_log_stream;
        g_log_stream = nullptr;
    }
    std::remove("stability_violations.csv");
    StabilityLogger::instance().set_log_file("stability_violations.csv");
}

bool check_log_contains(const char* pattern) {
    FILE* f = fopen("stability_violations.csv", "r");
    if (!f) return false;
    char buf[1024];
    bool found = false;
    while (fgets(buf, sizeof(buf), f)) {
        if (strstr(buf, pattern)) {
            found = true;
            break;
        }
    }
    fclose(f);
    return found;
}

#define CHECK(cond, msg) if (!(cond)) { std::cerr << "CHECK FAILED: " << msg << " at " << __FILE__ << ":" << __LINE__ << std::endl; exit(1); }

void test_tau_bounds() {
    std::cerr << "Testing Tau Bounds Guard..." << std::endl;
    float dt = 0.01f;
    LTC_X ltc(1, 1, dt);
    ltc.set_guard_mode(GuardMode::SOFT);
    clean_log();
    StabilityLogger::instance().set_log_file("stability_violations.csv");

    float u[1] = {0.0f};
    ltc.set_tau0(0, 2.0f); // Should be fine: 2.0 <= 100*0.01 = 1.0? Wait, 2.0 > 1.0! 
    ltc.get_tau(0, u);
    CHECK(check_log_contains("TAU_BOUNDS"), "Log should contain TAU_BOUNDS for 2.0");

    clean_log();
    ltc.set_tau0(0, 1e-5f); // 1e-5 < 1e-4. Should violate.
    ltc.get_tau(0, u);
    CHECK(check_log_contains("TAU_BOUNDS"), "Log should contain TAU_BOUNDS for 1e-5");

    std::cerr << "Tau Bounds Guard Verified (SOFT)." << std::endl;
}

void test_alpha_contractivity() {
    std::cerr << "Testing Alpha Contractivity Guard..." << std::endl;
    float dt = 0.01f;
    LTC_X ltc(1, 1, dt);
    ltc.set_guard_mode(GuardMode::SOFT);
    clean_log();
    StabilityLogger::instance().set_log_file("stability_violations.csv");

    ltc.set_tau0(0, 1e6f); 
    float u[1] = {0.0f};
    ltc.step(u);
    
    CHECK(check_log_contains("ALPHA_BOUNDS"), "Log should contain ALPHA_BOUNDS");
    std::cerr << "Alpha Contractivity Guard Verified (SOFT)." << std::endl;
}

void test_state_boundedness() {
    std::cerr << "Testing State Boundedness Guard..." << std::endl;
    float dt = 0.01f;
    LTC_X ltc(1, 1, dt);
    ltc.set_guard_mode(GuardMode::SOFT);
    clean_log();
    StabilityLogger::instance().set_log_file("stability_violations.csv");

    ltc.set_state(0, 2e6f);
    float u[1] = {0.0f};
    ltc.step(u);
    CHECK(check_log_contains("X_INF_NORM"), "Log should contain X_INF_NORM");
    std::cerr << "State Boundedness Guard Verified (SOFT)." << std::endl;
}

void test_clamp_mode() {
    std::cerr << "Testing CLAMP Mode..." << std::endl;
    float dt = 0.01f;
    LTC_X ltc(1, 1, dt);
    ltc.set_guard_mode(GuardMode::CLAMP);
    
    ltc.set_tau0(0, 5.0f); // max is 1.0
    float u[1] = {0.0f};
    float tau = ltc.get_tau(0, u);
    CHECK(tau <= 1.0f + 1e-6f, "Tau should be clamped to 1.0");
    
    ltc.set_state(0, 2e6f); // max is 1e6
    ltc.step(u);
    float state = ltc.get_states()[0];
    CHECK(std::abs(state) <= 1e6f + 1e-6f, "State should be clamped/scaled");
    
    std::cerr << "CLAMP Mode Verified." << std::endl;
}

void test_exp_safety() {
    std::cerr << "Testing Exp Safety Guard..." << std::endl;
    float dt = 0.01f;
    LTC_X ltc(1, 1, dt);
    ltc.set_guard_mode(GuardMode::CLAMP);
    
    ltc.set_tau0(0, 1.0f);
    ltc.set_alpha(0, 100.0f); 
    ltc.set_state(0, 1.0f);
    float u[1] = {0.0f};
    float tau = ltc.get_tau(0, u);
    CHECK(std::abs(tau - 1.0f) < 1e-6f, "Tau should be clamped to 1.0 due to max_tau");

    ltc.set_alpha(0, -100.0f); 
    tau = ltc.get_tau(0, u);
    float expected_tau = 1e-4f; 
    CHECK(std::abs(tau - expected_tau) < 1e-10f, "Tau should be clamped to min_tau");

    std::cerr << "Exp Safety Guard Verified." << std::endl;
}

int main() {
    try {
        test_tau_bounds();
        test_alpha_contractivity();
        test_state_boundedness();
        test_clamp_mode();
        test_exp_safety();
        std::cerr << "All US-004 Guard tests passed!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test failed: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}