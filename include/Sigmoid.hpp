#pragma once
#include "ActivationFunction.hpp"
#include <cmath>

///Implements the sigmoid activation function
namespace kc{
template <typename T = double>
class Sigmoid : public ActivationFunction<T>{
public:
    ///calculate the sigmoid activation value
    T activate(T z) override {
        return 1.0 / (1.0 + std::exp(-z));
    }
    ///calculate the derivative of the sigmoid function
    T derivative(T z) override {
        T a = activate(z);
        return a * (1.0 - a);
    }
};
}