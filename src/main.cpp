#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <cmath>
#include <fstream>
#include <string>
#include <iomanip>
#include <limits>

int main()
{
    const char* root ="models/mobilenetv2-12.onnx";
    Ort::Env env;
    Ort::RunOptions run_options;
    Ort::SessionOptions sessionoption;
    Ort::Session session(env, root, sessionoption);

    size_t num_input_nodes = session.GetInputCount();
    // 计算输入节点的数量（这是模型接收数据的入口）
    size_t num_output_nodes = session.GetOutputCount();
    // 计算输出节点的数量（这是模型输出数据的出口）
    //此处已知两个都是1.

    Ort::TypeInfo input_type_info = session.GetInputTypeInfo(0);
    // 获取第一个输入节点的类型信息
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();   
    // 获取输入张量的类型和形状信息     
    std::vector<int64_t> shape = input_tensor_info.GetShape();
    // 获取输入张量的形状信息（即每个维度的大小）类似（-1, 3, 224, 224）
    if(shape[0]==-1) shape[0] = 1;
    // 如果第一个维度是-1，表示批量大小不固定，这里将其设置为1，表示单个样本输入
    size_t element_count = 1;
    for (size_t i = 0; i < shape.size(); i++) element_count*=shape[i];
    std::vector<float> input_data(element_count, 0.0f);
    // 创建一个大小为element_count的浮点向量，并初始化为0.0f，作为输入数据的占位符
    OrtAllocatorType allocator_type = OrtArenaAllocator;// 设置分配器类型为Arena分配器（枚举值）
    OrtMemType mem_type = OrtMemTypeDefault;// 设置内存类型为默认类型（枚举值）
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(allocator_type, mem_type);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), element_count, shape.data(), shape.size());
    // 此处体现了ONNX Runtime的内存管理机制，创建一个输入张量，并将其与输入数据关联起来
    // 以及张量的本质就是一个多维数组，包含数据和形状信息
    /*bool is_tensor = input_tensor.IsTensor();
    size_t tensor_size = input_tensor.GetTensorTypeAndShapeInfo().GetElementCount();
    auto input_shape = input_tensor.GetTensorTypeAndShapeInfo().GetShape();
    std::cout << "Input " << i << " : is_tensor = " << is_tensor << std::endl;
    std::cout << "Input " << i << " : tensor_size = " << tensor_size << std::endl;
    for (size_t j = 0; j < input_shape.size(); j++)
    {
        std::cout << "Input " << i << " : dim " << j << "= " << input_shape[j] << std::endl;
    }*/
   
    /*Ort::TypeInfo output_type_info = session.GetOutputTypeInfo(0);
    auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> output_node_dims = output_tensor_info.GetShape();
    int output_element_count = 1;
    for(size_t i=0;i<output_node_dims.size();i++)
    {
        std::cout << "Output " << "0" << " : dim " << i << "= " << output_node_dims[i] << std::endl;
        output_element_count *= output_node_dims[i];
    }
    std::cout << "Output " << "0" << " : element_count = " << output_element_count << std::endl;*/
    
    // 获取输出张量的形状信息（1, 1000）是tensor的二唯shape
    //std::cout << "Output " << “ 0” << " : num_dims = " << output_node_dims.size() << std::endl;
    /*for (size_t j = 0; j < output_node_dims.size(); j++)
    {
            std::cout << "Output " << “0” << " : dim " << j << "= " << output_node_dims[j] << std::endl;
    }*/

    std::vector< std::string > input_name = session.GetInputNames();
    std::vector< std::string > output_name = session.GetOutputNames();
    const char* input_names[] = { input_name[0].c_str() };
    const char* output_names[] = { output_name[0].c_str() };
    std::vector<Ort::Value> out_tensor = session.Run(run_options,
                                        input_names, &input_tensor, 1,
                                        output_names, 1);

    

    bool is_tensor = out_tensor[0].IsTensor();
    if(!is_tensor)
    {
        std::cout << "Output " << "0" << " : is_tensor = " << is_tensor << std::endl;
        return -1;
    }
    auto out_tensor_info = out_tensor[0].GetTensorTypeAndShapeInfo();
    // 获取输出张量的类型和形状信息
    size_t out_tensor_size = out_tensor_info.GetElementCount();
    auto output_shape = out_tensor_info.GetShape();
    // auto 其实是const float* output_data;
    ONNXTensorElementDataType output_type = out_tensor_info.GetElementType();
    // 获取输出张量的数据类型
    if(output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        std::cout << "Output Type : float32" << std::endl;
        auto* output_data = out_tensor[0].GetTensorData<float>();
        size_t invalid_count = 0;
        // 统计输出张量中无效（非有限）元素的数量
        float out_max, out_min;
        bool has_valid = false;

        std::ofstream file("cpp_output.txt");    
        // 创建并开启文件流；
        file << std::defaultfloat
        << std::setprecision(
         std::numeric_limits<float>::max_digits10
        );// 设置输出格式为默认浮点数格式，并设置精度为float类型的最大有效数字位数
        for(size_t i=0;i<out_tensor_size;i++)
        {
            if(!std::isfinite(output_data[i]))
            {
                invalid_count++;
            }
            else if(!has_valid)
            {
                out_max = output_data[i];
                out_min = output_data[i];
                has_valid = true;
            }
            else
            {
                if(output_data[i] > out_max) out_max = output_data[i];
                if(output_data[i] < out_min) out_min = output_data[i];
            }
            file << "Output " << "0" << " : output_data[" << i << "] = " << output_data[i] << std::endl;           
        }
        if(invalid_count ==out_tensor_size) 
        {
            std::cout << "Output " << "0" << " : all elements are non-finite." << std::endl;
            return -1;
        }
        std::cout << "Output " << "0" << " : Non-finite elements = " << invalid_count << std::endl;
        std::cout << "Output " << "0" << " : max = " << out_max << ", min = " << out_min << std::endl;
    }
    /*std::cout << "Output " << "0" << " : is_tensor = " << is_tensor << std::endl;
    std::cout << "Output " << "0" << " : tensor_size = " << tensor_size << std::endl;
    for (size_t j = 0; j < output_shape.size(); j++)
    {
        std::cout << "Output " << "0" << " : dim " << j << "= " << output_shape[j] << std::endl;
    }*/

    
return 0;
}  