#pragma once
#include <vector>
#include "Neuron.hpp"
#include "ActivationFunction.hpp"

namespace kc{
///representation of a single layer of a network layer 
template <typename T = double>
class Layer{
private:
    std::vector<Neuron<T>> neurons;                                 ///Neurons which belongs to the layer
    std::vector<T> lastInputs;                                      ///inputs of the last forward propagation
public:
    /**
     * Creates a layer with randomly initialized neurons
     * inp represents number of inputs for one neuron
     * neuronCount is a number of neurons in one layer
     * activ, pointer for activation function
     */
    Layer(int inp, int neuronCount, ActivationFunction<T>* activ);
    /**
     * Creates a layer using vector of neurons
     * inputNeurons is a vector of neurons
     */
    Layer(const std::vector<Neuron<T>>& inputNeurons);
    /**
     * making forward propagation
     */
    std::vector<T> forward(const std::vector<T>& inputs); 
    /**
     * making backward propagation
     */
    std::vector<T> backward(const std::vector<T>& gradients);
    /**
     * this method updates weights and biases in each epoch
     */       
    void update(T lrate);   
    /**
     * this getter returns number of neurons in the layer
     */                                        
    int getNeuronCount() const;                                                     
};
}