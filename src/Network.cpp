#include <stdexcept>
#include "Network.hpp"

namespace kc{
template <typename T>
Network<T>::Network(const std::vector<int>& architecture, T lrate, ActivationFunction<T>* activ){
    if(architecture.size() < 2){
        throw std::invalid_argument("invalid size of architecture");
        }
    for(int i = 0; i < architecture.size(); i++){
        if(architecture[i] <= 0){
            throw std::invalid_argument("invalid value of architecture elements");
            }
        }
    if(lrate <= 0 || lrate > 1){
        throw std::invalid_argument("invalid value of learning ratio");
    }
    if(activ == nullptr){
        throw std::invalid_argument("invalid value of activation function");
    }
    lratio = lrate;
    activation = activ;
    for(int i = 0; i < architecture.size() - 1; i++){
        Layer<T> layer(architecture[i], architecture[i+1], activation);
        layers.push_back(layer);
    }
}
template <typename T>
Network<T>::Network(const std::vector<int>& architecture, ActivationFunction<T>* activ){
    if(architecture.size() < 2){
        throw std::invalid_argument("wrong size of architecture");
    }
    for(int i = 0; i < architecture.size(); i++){
        if(architecture[i] <= 0){
            throw std::invalid_argument("invalid value of architecture elements");
        }
    }
    if(activ == nullptr){
        throw std::invalid_argument("invalid activation function");
    }
    lratio = 0.2;
    activation = activ;
    for(int i = 0; i < architecture.size() - 1; i++){
        Layer<T> layer(architecture[i], architecture[i+1], activation);
        layers.push_back(layer);
    }
}
template<typename T>
std::vector<T> Network<T>::forward(const std::vector<T>& inputs){
    std::vector<T> outputs(inputs);
    for(int i = 0; i < layers.size(); i++){
        outputs = layers[i].forward(outputs);
    }
    return outputs;
}
template<typename T>
T Network<T>::calcLoss(const std::vector<T>& outputs, const std::vector<T>& target){
    if(outputs.size() < 1){
        throw std::invalid_argument("wrong size of vector outputs");
    }
    if(outputs.size() != target.size()){
        throw std::invalid_argument("invalid size of vectors");
    }
    T sum{};
    for(int i = 0; i < outputs.size(); i++){
        sum += (outputs[i] - target[i]) * (outputs[i] - target[i]);
    }
    sum = sum / outputs.size();
    return sum;
}
template<typename T>
void Network<T>::backward(const std::vector<T>& outputs, const std::vector<T>& target){
    if(outputs.size() < 1){
        throw std::invalid_argument("wrong size of vector outputs");
    }
    if(outputs.size() != target.size()){
        throw std::invalid_argument("invalid size of vectors");
    }
    std::vector<T> gradients;
    T o_number = outputs.size();
    for(int i = 0; i < outputs.size(); i++){
        gradients.push_back((2.0/o_number) * (outputs[i] - target[i]));
    }
    for(int i = layers.size() - 1; i >= 0; i--){
        gradients = layers[i].backward(gradients);
    }
}
template <typename T>
void Network<T>::update(){
    for(int i = 0; i < layers.size(); i++){
        layers[i].update(lratio);
    }
}
template <typename T>
T Network<T>::train(const std::vector<T>& inputs, const std::vector<T>& target){
    std::vector<T> outputs = forward(inputs);
    T loss = calcLoss(outputs, target);
    backward(outputs, target);
    update();
    return loss;
}
template <typename T>
void Network<T>::fit(const std::vector<std::vector<T>>& inputs, const std::vector<std::vector<T>>& targets, int epoch){
    if(inputs.size() < 1){
        throw std::invalid_argument("invalid size of inputs");
    }
    if(inputs.size() != targets.size()){
        throw std::invalid_argument("sizes doesnt match");
    }
    if(epoch < 1){
        throw std::invalid_argument("invalid number of epochs");
    }
    lossHistory.clear();
    for(int i = 0; i < epoch; i++){
        T sum{};
        for(int j = 0; j < inputs.size(); j++){
            sum += train(inputs[j], targets[j]);
        }
        sum = sum / inputs.size();
        lossHistory.push_back(sum);
    }
}
template <typename T>
int Network<T>::getLayerCount() const{
    return layers.size();
}
template <typename T>
T Network<T>::getLearningRate() const{
    return lratio;
}
template <typename T>
void Network<T>::setLearningRate(T lrat){
    if(lrat <= 0 || lrat > 1){
        throw std::invalid_argument("invalid value of lrat");
    }
    lratio = lrat;
}
template <typename T>
std::vector<T> Network<T>::getLossHistory() const{
    return lossHistory;
}
}
template class kc::Network<double>;
template class kc::Network<float>;