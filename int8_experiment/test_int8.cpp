#include "ltc_x/core/ltc_x.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
void require(bool ok, const char* what) { if(!ok) throw std::runtime_error(what); }
int main() {
  double worst=0;
  for(unsigned n: {1u,8u,17u,32u}) for(unsigned m: {1u,3u,17u}) {
    ltc_x::LTC_X f(n,m,0.01f), q(n,m,0.01f);
    for(unsigned i=0;i<n;i++) {
      for(unsigned j=0;j<n;j++) {
        float w=0.3f*std::sin(float(i*17+j+1))/n;
        f.set_weight(i,j,w);q.set_weight(i,j,w);
      }
      for(unsigned j=0;j<m;j++) {
        float w=0.4f*std::cos(float(i+j*3+1))/m;
        f.set_input_weight(i,j,w);q.set_input_weight(i,j,w);
      }
      f.set_state(i,0.1f*std::sin(float(i)));q.set_state(i,0.1f*std::sin(float(i)));
    }
    q.quantize_current_weights();
    std::vector<float> u(m);
    for(unsigned t=0;t<50;t++) {
      for(unsigned j=0;j<m;j++) u[j]=std::sin(float(t+j)*0.2f);
      f.step_float32(u.data());q.step_int8(u.data());
      for(unsigned i=0;i<n;i++) {
        double error=std::abs(double(f.get_states()[i])-q.get_states()[i]);
        require(std::isfinite(error),"nonfinite trajectory");
        worst=std::max(worst,error);require(error<0.005,"fixture error exceeds gate");
      }
    }
  }
  { ltc_x::LTC_X z(17,3,0.01f);z.quantize_current_weights();float u[3]={0,0,0};
    for(int t=0;t<50;t++)z.step_int8(u);
    for(int i=0;i<17;i++)require(z.get_states()[i]==0,"zero fixture"); }
  // Saturation is deliberate, not equivalence for arbitrary inputs.
  { ltc_x::LTC_X a(1,1,0.01f), b(1,1,0.01f);
    a.set_input_weight(0,0,1);b.set_input_weight(0,0,1);
    a.quantize_current_weights();b.quantize_current_weights();
    float u=1,v=3;a.step_int8(&u);b.step_int8(&v);
    require(a.get_states()[0]==b.get_states()[0],"activation clipping boundary"); }
  for(unsigned n:{0u,4097u}) {
    bool rejected=false;try {ltc_x::LTC_X bad(n,1,0.01f);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"dimension validation");
  }
  bool rejected=false;try {ltc_x::LTC_X bad(1,1,-1);}catch(const std::invalid_argument&){rejected=true;}
  require(rejected,"dt validation");
  std::cout<<"PASS 12 trajectory fixtures x 50 steps; zero, saturation, invalid bounds. Max absolute error "<<worst<<"\n";
}
