#pragma once
#include <vector>
#include "Layer.hpp"
#include "ActivationFunction.hpp"

namespace kc{
template <typename T = double>
class Network{
private:
    ///layers - a vector in which layers are stored, 
    std::vector<Layer<T>> layers;      

    ///this parameter determins how we update the weights and bias
    T lratio;   

    ///pointer to the activation function                 
    ActivationFunction<T>* activation; 

    ///this vector stores the mean value of loss of each epoch
    std::vector<T> lossHistory;         
public:
    /**
     * constructor creates a eural network based on parameters provided by the user
     * architecture is a size of next layer
     * lrate this is parameter which determins how to update the weights and bias
     * activ is a pointer to the activation funciton
     * this method checks the validity of the entered parameters
     * saves the learning rate
     * creates objects of layer class
     * puts this objects to the layers vector
     */
    Network(const std::vector<int>& architecture, T lrate, ActivationFunction<T>* activ);
    /**
     * this constructor is similar to the first, but the user doesn't enter a learning ratio 
     */
    Network(const std::vector<int>& architecture, ActivationFunction<T>* activ);

    ///default dectructor, works when objects are removed 
    ~Network() = default;

    /**
     * manages the calculation of the outputs
     * calculations are performed by methods of the layer and neuron classes
     */ 
    std::vector<T> forward(const std::vector<T>& inputs);
    /**
     * this method calcs the value of loss function MSE, compare the output with the target value
     */
    T calcLoss(const std::vector<T>& outputs, const std::vector<T>& target);
    /**
     * first step is calculate the gradients of weights and biases
     * next step: form last to the first layer this method performs backpropagation
     * Layer::backward(), the results will be saved in neurons.
     */
    void backward(const std::vector<T>& outputs, const std::vector<T>& target);
    /**
     * result of this method is new weight and new bias of every neuron, 
     * based on gradients which was calculated in previous methods
     */
    void update();
    /**
     * this method is making one complit learning iteration based on one training sample
     * 1. forward() - calculate the output
     * 2. calcloss() - calculate error
     * 3. backward() - backward propagation
     * 4. update() - this method is responsible for new weights and new biases
     * 5. returns value of error (before update)
     */
    T train(const std::vector<T>& inputs, const std::vector<T>& target);
    /**
     * execution of the algorithm for a specified number of epochs
     * inputs - samples of inputs
     * targets - values that we want to obtain
     * epoch - number of learning iterations 
     * this method has 2 loops, external passes through the epochs
     * the inner one iterates over the samples 
     */
    void fit(const std::vector<std::vector<T>>& inputs, const std::vector<std::vector<T>>& targets, int epoch);
    /**
     * returns number of layers - size of layers vector
     */
    int getLayerCount() const;
    /**
     * returns the learning rate, from lratio
     */
    T getLearningRate() const;
    /**
     * enables us to change the value of learning rate in range (0, 1]
     */
    void setLearningRate(T lrat);
    /**
     * returns copy of lossHistory vector which one stores values of loss function in each epoch.
     */
    std::vector<T> getLossHistory() const;
};

}