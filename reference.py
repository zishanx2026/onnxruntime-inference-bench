import onnxruntime as ort
import numpy as np

model_path = "models/mobilenetv2-12.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
    )

input_data = np.zeros(
    (1, 3, 224, 224),
    dtype=np.float32
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

outputs = session.run(
    [output_name],
    {input_name: input_data}
)

output_data = outputs[0]

if output_data.shape != (1, 1000):
    raise ValueError("Unexpected output shape.")
if output_data.dtype != np.float32:
    raise ValueError("Unexpected output dtype.")

python_data = output_data.flatten()

for i in range(5):
    print(python_data[i])

cpp_data = np.loadtxt(
    "cpp_output.txt",
    dtype=np.float32
)
if cpp_data.shape != python_data.shape:
    raise ValueError("Output shape mismatch.")

if not np.all(np.isfinite(cpp_data)):
    raise ValueError("C++ output contains non-finite values.")
if not np.all(np.isfinite(python_data)):
    raise ValueError("Python output contains non-finite values.")

abs_error = np.abs(
    cpp_data.astype(np.float64)
    - python_data.astype(np.float64)
)
print("Absolute Error:")
for i in range(5):
    print(abs_error[i])

max_error = np.max(abs_error)
mean_error = np.mean(abs_error)
print("Max Error:", max_error)
print("Mean Error:", mean_error)

is_close = np.allclose(
    cpp_data,
    python_data,
    rtol=1e-5,
    atol=1e-8
)

if not is_close:
    raise ValueError("Output validation failed.")

print("Output validation: PASS")
