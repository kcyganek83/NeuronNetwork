#include <cstdlib>
#include <stdexcept>
#include "Neuron.hpp"

namespace kc{
template <typename T>
Neuron<T>::Neuron(int inp, ActivationFunction<T>* activation){
    if(inp <= 0){
        throw std::invalid_argument("invalid number of inputs");
    }
    if(activation == nullptr){
        throw std::invalid_argument("function activation error");
    }
    activ = activation;

    weights.resize(inp);
    weightGrad.resize(inp);
    bias = (rand() % 21 - 10) / 10.0; 
    for (int i = 0; i < weights.size(); i++){
        weights[i] = (rand() % 21 - 10) / 10.0;
    }
}
template <typename T>
Neuron<T>::Neuron(const std::vector<T>& w, T b, ActivationFunction<T>* a){
    if(w.size() <= 0){
        throw std::invalid_argument("invalid size of weights vector");
    }
    if(a == nullptr){
        throw std::invalid_argument("function activation error");
    }
    weights = w;
    bias = b;
    weightGrad.resize(w.size());
    activ = a;
}
template <typename T>
T Neuron<T>::forward(const std::vector<T>& inputs){
    T sum{};
    if(inputs.size() != weights.size()){
        throw std::invalid_argument("size doesnt fit");
    }
    for(int i = 0; i < weights.size(); i++){
        sum += weights[i] * inputs[i];
    }
    z = sum + bias;
    output = activ->activate(z);
    return output;
}
template <typename T>
void Neuron<T>::calcDelta(T gradient){
    delta = gradient * activ->derivative(z);
}
template <typename T>
void Neuron<T>::calcGrad(const std::vector<T>& inputs){
    if(inputs.size() != weights.size()){
        throw std::invalid_argument("size doesnt fit");
    }
    biasGrad = delta;
    for(int i = 0; i < weights.size(); i++){
        weightGrad[i] = delta * inputs[i];
    }
}
template <typename T>
void Neuron<T>::update(T lrate){
    if(lrate <= 0 || lrate > 1){
        throw std::invalid_argument("invalid value of lrate");
    }
    bias = bias - lrate*biasGrad;
    for(int i = 0; i < weightGrad.size(); i++){
        weights[i] = weights[i] - lrate*weightGrad[i];
    }
}
template <typename T>
T Neuron<T>::getOutput() const{
    return output;
}
template <typename T>
T Neuron<T>::getDelta() const{
    return delta;
}
template <typename T>
T Neuron<T>::getWeight(int idx) const{
    if(idx < 0 || idx >= weights.size()){
        throw std::out_of_range("Invalid weight index");
    }
    return weights[idx];
}
template <typename T>
int Neuron<T>::getInputCount() const{
    return weights.size();
}
}
template class kc::Neuron<double>;
template class kc::Neuron<float>;
