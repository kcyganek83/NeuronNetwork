#pragma once

/// abstract base class for activation functions
 
namespace kc{
    template <typename T = double>
    ///template default setup to double, for better precision
class ActivationFunction{
public:
    virtual T activate(T z) = 0;
    virtual T derivative(T z) = 0;
    /**
     * calculate activation function values,
     * z is weighted sum of inputs but also adding bias,
     * calculate activation function derivative
     * activate returns activation funciton value,
     * derivative returns derivative value of z,
     */

    virtual ~ActivationFunction() = default;
    ///virtual destructor of the base class
};
}