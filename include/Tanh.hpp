#pragma once
#include "ActivationFunction.hpp"
#include <cmath>

///implements the Tanh activate function 
namespace kc{
template <typename T = double>
class Tanh : public ActivationFunction<T>{
public:
    ///calculate the Tanh activation function valule  
    T activate(T z) override{
        return (std::exp(z) - std::exp(-z))/(std::exp(z) + std::exp(-z));
    } 
    ///calculate the derivative of Tanh activation function value,
    T derivative(T z) override{
        T tanh = activate(z);
        return 1-tanh*tanh;
    }
};
}