#include "ltc_baseline.hpp"
#include <iostream>
#include <cassert>
#include <vector>
#include <cmath>

int main() {
    // 2 neurons, 1 input, dt=0.1
    ltc_x::BaselineLTC model(2, 1, 0.1f);
    
    // Initial states are 0.0f
    
    // Set parameters
    model.set_tau(0, 1.0f);
    model.set_tau(1, 2.0f);
    
    // W = [0.0  0.5]
    //     [0.0  0.0]
    model.set_weight(0, 1, 0.5f);
    
    // U = [0.0]
    //     [1.0]
    model.set_input_weight(1, 0, 1.0f);
    
    // Input u = [1.0]
    float u[] = {1.0f};
    
    // Step 1
    model.step(u);
    
    const float* states = model.get_states();
    
    // Neuron 0: dx0/dt = -(1/1.0)*0.0 + 0.0*tanh(0.0) + 0.5*tanh(0.0) + 0.0*1.0 = 0.0
    // x0(t+1) = 0.0 + 0.1 * 0.0 = 0.0
    
    // Neuron 1: dx1/dt = -(1/2.0)*0.0 + 0.0*tanh(0.0) + 0.0*tanh(0.0) + 1.0*1.0 = 1.0
    // x1(t+1) = 0.0 + 0.1 * 1.0 = 0.1
    
    std::cout << "Step 1 - State 0: " << states[0] << " (Expected 0.0)" << std::endl;
    std::cout << "Step 1 - State 1: " << states[1] << " (Expected 0.1)" << std::endl;
    
    assert(std::abs(states[0] - 0.0f) < 1e-6);
    assert(std::abs(states[1] - 0.1f) < 1e-6);
    
    // Step 2
    model.step(u);
    // Neuron 0: dx0/dt = -(1/1.0)*0.0 + 0.0*tanh(0.0) + 0.5*tanh(0.1) + 0.0*1.0 = 0.5 * tanh(0.1)
    // tanh(0.1) approx 0.099667
    // dx0/dt approx 0.049833
    // x0(t+2) = 0.0 + 0.1 * 0.049833 = 0.0049833
    
    // Neuron 1: dx1/dt = -(1/2.0)*0.1 + 0.0 + 0.0 + 1.0*1.0 = -0.05 + 1.0 = 0.95
    // x1(t+2) = 0.1 + 0.1 * 0.95 = 0.1 + 0.095 = 0.195
    
    std::cout << "Step 2 - State 0: " << states[0] << " (Expected ~0.0049833)" << std::endl;
    std::cout << "Step 2 - State 1: " << states[1] << " (Expected 0.195)" << std::endl;
    
    assert(std::abs(states[0] - 0.0049833f) < 1e-5);
    assert(std::abs(states[1] - 0.195f) < 1e-6);
    
    std::cout << "Baseline LTC implementation verification PASSED!" << std::endl;
    
    return 0;
}
