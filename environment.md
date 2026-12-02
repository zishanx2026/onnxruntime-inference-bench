# Inference Bench — Environment Record

## 盘点时间
2026-11-16

---

## 操作系统
- OS: Ubuntu 22.04 (jammy)
- 架构: x86_64

---

## C++ 编译器
- 名称: GCC (g++)
- 版本: 11.4.0 (Ubuntu 11.4.0-1ubuntu1~22.04.3)
- 是否可用: 是
- 备注: 无

---

## CMake
- 版本: 3.22.1
- 是否可用: 是
- 备注: 低于 ORT 官方 C++ sample 的 `cmake_minimum_required(3.28)`。
  该 3.28 要求针对“从源码编译 ORT 本身”；本项目的场景是链接
  预编译包，自写 CMakeLists 使用 `cmake_minimum_required(VERSION 3.22)` 即可，
  不升级 CMake。

---

## ONNX Runtime
- 是否已获取 ORT C++ release 包: 是
- ORT 版本（C++）: 1.31.0
- 平台/架构: linux-x64（CPU 版，非 GPU/CUDA）
- 安装路径: /home/cynia/opt/onnxruntime
- ORT_ROOT 环境变量: 已 export，且已写入 ~/.bashrc 持久化
- include 目录是否存在: 是
  - `onnxruntime_cxx_api.h`: 存在
- lib 目录是否存在: 是
  - `libonnxruntime.so`: 存在
- 包管理器安装记录: 未通过 apt 安装（`dpkg -l | grep -i onnx` 无输出）
- 备注: 与 conda Python 版 onnxruntime 1.31.0 版本一致，避免头文件/库
  版本错配。安装过程：wget release 包 → mkdir -p ~/opt → tar -xzf
  -C ~/opt → mv 为 ~/opt/onnxruntime。

### 附：Python 版 ORT（仅作记录，不用于 C++ 构建）
- 版本: 1.31.0
- 路径: /home/cynia/miniconda3/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.0
- 说明: Python 包不附带 C++ 头文件，不能直接用于 C++ 编译。

---

## 分类模型
- 是否已有可用 ONNX 分类模型: 否
- 已发现的 .onnx 文件:
  1. `/home/cynia/runs/pose/first_try-3/weights/best.onnx`
     —— YOLO pose 模型，输出为关键点/检测，不是分类模型
  2. `miniconda3/.../onnx/backend/test/data/pytorch-converted/*/model.onnx`
     —— ONNX backend 算子测试数据，非完整分类网络
- 模型文件名 / 路径: 无可用分类模型
- 已知输入 shape: 不适用
- 已知输出类别数: 不适用
- 备注: 候选来源为 ONNX Model Zoo（SqueezeNet / MobileNet）或
  Lite.AI.ToolKit。Day 02~03 再补，不在 Day 01 解决。

---

## 今日结论
- 当前环境是否可以编译 ORT 程序: **可以**
  （GCC 11.4 + CMake 3.22.1 + ORT 1.31.0 C++ 包，头文件与库均就位）
- 如果缺环境，缺少什么:
  1. 无阻塞项。
  2. 非阻塞：尚无 ONNX 分类模型，Day 02~03 再补。
- 下一步:
  - Day 02：写最小 CMakeLists.txt，使用
    `cmake_minimum_required(VERSION 3.22)`；include `${ORT_ROOT}/include`；
    link `${ORT_ROOT}/lib/libonnxruntime.so`；编译一个只创建 `Ort::Env`
    的程序，验证编译 → 链接 → 运行整条链路。

---

## 环境变量持久化
- [x] 将 `export ORT_ROOT="$HOME/opt/onnxruntime"` 写入 ~/.bashrc
- [x] 执行 `source ~/.bashrc` 并验证 `echo $ORT_ROOT` 输出
      `/home/cynia/opt/onnxruntime`