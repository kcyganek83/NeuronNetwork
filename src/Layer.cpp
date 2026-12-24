#include <stdexcept>
#include "Layer.hpp"

namespace kc{
template <typename T>
Layer<T>::Layer(int inp, int neuronCount, ActivationFunction<T>* activ){
    if(inp <= 0){
            throw std::invalid_argument("Invalid number of inputs");
        }
        if(neuronCount <= 0){
            throw std::invalid_argument("Invalid number of neurons");
        }
        if(activ == nullptr){
            throw std::invalid_argument("Invalid activation function");
        }
        for(int i = 0; i < neuronCount; i++){
            Neuron<T> neuron(inp, activ);
            neurons.push_back(neuron);
        }
    }
template <typename T>
Layer<T>::Layer(const std::vector<Neuron<T>>& inputNeurons){
    if(inputNeurons.size() <= 0){
            throw std::invalid_argument("invalid size of neuron vector");
        }
        int inputCount = inputNeurons[0].getInputCount();
        for(int i = 1; i < inputNeurons.size(); i++){
            int iCount = inputNeurons[i].getInputCount();
            if(iCount != inputCount){
                throw std::invalid_argument("invalid size of entry neuron values");
            }
        }
        neurons = inputNeurons;
    }
template <typename T>
std::vector<T> Layer<T>::forward(const std::vector<T>& inputs){
    if(inputs.size() != neurons[0].getInputCount()){
        throw std::invalid_argument("wrong size of vector");
    }
    lastInputs = inputs;
    std::vector<T> outputs;
    for(int i = 0; i < neurons.size(); i++){
        outputs.push_back(neurons[i].forward(inputs));  
    }
    return outputs;
}
template <typename T>
std::vector<T> Layer<T>::backward(const std::vector<T>& gradients){
    if(gradients.size() != neurons.size()){
        throw std::invalid_argument("invalid size of gradients vector");
    }
    if(lastInputs.size() <=0){
        throw std::invalid_argument("lastInputs is empty");
    }
    std::vector<T> inputGrad(lastInputs.size(), 0);
    for(int i = 0; i < neurons.size(); i++){
        neurons[i].calcDelta(gradients[i]);
        neurons[i].calcGrad(lastInputs);
    }
    for(int i = 0; i < neurons.size(); i++){
        for(int j = 0; j < lastInputs.size(); j++){
            inputGrad[j] += neurons[i].getWeight(j) * neurons[i].getDelta();
        }
    }
    return inputGrad;
}
template<typename T>
void Layer<T>::update(T lrate){
    for(int i = 0; i < neurons.size(); i++){
        neurons[i].update(lrate);
    }
}
template <typename T>
int Layer<T>::getNeuronCount() const{
    return neurons.size();
}
}
template class kc::Layer<double>;
template class kc::Layer<float>;