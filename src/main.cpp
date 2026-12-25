#include <iostream>
#include "Network.hpp"
#include "Sigmoid.hpp"
#include "Tanh.hpp"
#include <exception>
#include <fstream>

int main(){
    try{
    kc::Tanh<double> activ;
    kc::Network<double> net({2,4,3,1}, 0.1, &activ);
    
    std::vector<std::vector<double>> inputs = {{0,0}, {1,0}, {0,1}, {1,1}};
    std::vector<std::vector<double>> targets = {{1}, {0}, {0}, {1}};    ///XNOR

    net.fit(inputs, targets, 500);

    for(int i = 0; i < inputs.size(); i++){
        std::cout << net.forward(inputs[i])[0] << std::endl;
    }
    }
    catch(const std::exception& e){
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}