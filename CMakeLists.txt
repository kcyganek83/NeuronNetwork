cmake_minimum_required(VERSION 3.16)

project(NeuronNetwork)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(NeuronNetwork
	src/main.cpp
	src/Neuron.cpp
	src/Layer.cpp
	src/Network.cpp
)

target_include_directories(NeuronNetwork PRIVATE include)