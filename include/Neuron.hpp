#pragma once
#include <vector>
#include "ActivationFunction.hpp"

namespace kc{
template<typename T = double>
///class for one neuron reprezentation
class Neuron{
private:
    std::vector<T> weights;                                     ///inputed weights                      
    std::vector<T> weightGrad;                                  ///gradients of wieghts
    T bias{};                                                   ///neuron bias
    T biasGrad{};                                               ///bias after gradient
    T z{};                                                      ///weighted sum before activation
    T output{};                                                 ///output after activation
    T delta{};                                                  ///Loss derivative 
    ActivationFunction<T>* activ;                               ///polimorfizm function activation
public:
    /**
     * inp - number of neuron inputs, activ pointer to the activation function
     */
    Neuron(int inp, ActivationFunction<T>* activation);         
    Neuron(const std::vector<T>& w, T b, ActivationFunction<T>* a);
    /**
     * forward propagation and returns the neuron output
     */
    T forward(const std::vector<T>& inputs);  
    /**
     * calculates the delta using gradient
     */                  
    void calcDelta(T gradient);        
    /**
     * calculate the gradients of weights and bias
     */                         
    void calcGrad(const std::vector<T>& inputs);  
    /**
     * updates weights and bias using gradient descent
     */              
    void update(T lrate);  
    /**
     * returns the neuron output
     */                                     
    T getOutput() const;   
    /**
     * returns the neuron delta
     */                                     
    T getDelta() const;       
    /**
     * returns the weight at 
     */                                  
    T getWeight(int idx) const; 
    /**
     * returns the number of inputs which is equal to the number of weights
     */                                
    int getInputCount() const;
};
}