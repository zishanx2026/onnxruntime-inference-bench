#include <iostream>
#include <vector>
#include <cstdint>
#include <onnxruntime_cxx_api.h>
#include <cmath>
#include <fstream>
#include <string>
#include <iomanip>
#include <limits>
#include <algorithm>

int main()
{
    const char* root ="models/mobilenetv2-12.onnx";
    Ort::Env env;
    Ort::RunOptions run_options;
    Ort::SessionOptions sessionoption;
    Ort::Session session(env, root, sessionoption);

    size_t num_input_nodes = session.GetInputCount();
    size_t num_output_nodes = session.GetOutputCount();
    if (num_input_nodes != 1 || num_output_nodes != 1)
    {
        std::cerr << "Only single-input, single-output models are supported.\n";
        return -1;
    }

    Ort::TypeInfo input_type_info = session.GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();   
    // 确保模型要求的数据类型与后面创建的 CreateTensor<float>() 一致
    if(input_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        std::cerr << "Unsupported input type.\n";
        return -1;
    }
    std::vector<int64_t> shape = input_tensor_info.GetShape();
    // 如果不检查输入张量的维度，可能会导致后续代码在访问 shape 时出现越界访问和未定义行为。
    if(shape.size() != 4)
    {
        std::cerr << "Expected a 4D input tensor.\n";
        return -1;
    }
    // 设置batch size为1，为了测试性能基线。
    if(shape[0]==-1) shape[0] = 1;
    // 检查输入张量的形状是否符合预期，元素数量计算也不会面临负数维度和乘法溢出的问题
    if(shape != std::vector<int64_t>{1, 3, 224, 224})
    {
        std::cerr << "Unsupported input shape.\n";
        return -1;
    }
    size_t element_count = 1;
    for (size_t i = 0; i < shape.size(); i++) element_count*=shape[i];
    std::vector<float> input_data(element_count, 0.0f);

    auto memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator,
        OrtMemTypeDefault
    );
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), 
                                    element_count, shape.data(), shape.size());
 
    std::vector< std::string > input_name = session.GetInputNames();
    std::vector< std::string > output_name = session.GetOutputNames();
    const char* input_names[] = { input_name[0].c_str() };
    const char* output_names[] = { output_name[0].c_str() };
    std::vector<Ort::Value> out_tensor = session.Run(run_options,
                                        input_names, &input_tensor, 1,
                                        output_names, 1);

    // 前后有序，假设 out_tensor 是空的，程序会先访问 out_tensor[0]，造成越界访问和未定义行为。
    if(out_tensor.empty()|| !out_tensor[0].IsTensor())
    {
        std::cerr << "Missing or invalid output tensor.\n";
        return -1;
    }
    auto out_tensor_info = out_tensor[0].GetTensorTypeAndShapeInfo();
    size_t out_tensor_size = out_tensor_info.GetElementCount();
    if(out_tensor_info.GetShape()!= std::vector<int64_t>{1, 1000})
    {
        std::cerr << "Unexpected output shape.\n";
        return -1;
    }
    if(out_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        std::cerr << "Unsupported output type.\n";
        return -1;
    }
    std::cout << "Output Type : float32" << std::endl;
    auto* output_data = out_tensor[0].GetTensorData<float>();
    size_t invalid_count = 0;
    // 统计输出张量中无效（非有限）元素的数量
    float out_max = std::numeric_limits<float>::lowest();
    float out_min = std::numeric_limits<float>::max();

    std::ofstream file("cpp_output.txt");    
    if(!file.is_open())
    {
        std::cerr << "Failed to open output file.\n";
        return -1;
    }

    file << std::defaultfloat
           << std::setprecision(
         std::numeric_limits<float>::max_digits10
        );
    

    for(size_t i=0;i<out_tensor_size;i++)
    {
        file << output_data[i] << '\n';   
        if(!std::isfinite(output_data[i]))
        {
            invalid_count++;
            continue;
        }
    
        out_max = std::max(output_data[i], out_max);
        out_min = std::min(output_data[i], out_min);
                
    }
    file.close();

    if(file.fail())
    {
        std::cerr << "Failed to write or close output file.\n";
        return -1;
    }

    if(invalid_count ==out_tensor_size) 
    {
        std::cout << "All elements are non-finite.\n"; 
        return -1;
    }
   
    std::cout << " max = " << out_max << " min = " << out_min << std::endl;
    
    if(invalid_count !=0)
    {
        std::cerr << "Output validation failed.\n";
        return -1;
    } 
     
    return 0;
}  