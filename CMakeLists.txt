cmake_minimum_required(VERSION 3.22)

project(InferenceBench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(bench src/main.cpp)

set(ONNXRUNTIME_ROOT 
    "/home/cynia/opt/onnxruntime")

set(ONNXRUNTIME_INCLUDE_DIR 
    "${ONNXRUNTIME_ROOT}/include")

set(ONNXRUNTIME_LIB 
    "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")

target_include_directories(bench PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})

target_link_libraries(bench PRIVATE ${ONNXRUNTIME_LIB})