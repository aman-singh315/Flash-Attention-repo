```
2.14.1+cu130 Tesla T4
default       2.499 ms      6876 GFLOPS  max_err=2.98e-04
efficient     2.484 ms      6915 GFLOPS  max_err=2.98e-04
math         12.776 ms      1345 GFLOPS  max_err=2.44e-04
flash      unavailable: RuntimeError
/tmp/ipykernel_571/847575019.py:36: UserWarning: Memory efficient kernel not used because: (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:1240.)
  f = lambda: F.scaled_dot_product_attention(q, k, v)
/tmp/ipykernel_571/847575019.py:36: UserWarning: Memory Efficient attention has been runtime disabled. (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/transformers/sdp_utils_cpp.h:600.)
  f = lambda: F.scaled_dot_product_attention(q, k, v)
/tmp/ipykernel_571/847575019.py:36: UserWarning: Flash attention kernel not used because: (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:1242.)
  f = lambda: F.scaled_dot_product_attention(q, k, v)
/tmp/ipykernel_571/847575019.py:36: UserWarning: Flash attention only supports gpu architectures in the range [sm80, sm121]. Attempting to run on a sm 7.5 gpu. (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:457.)
  f = lambda: F.scaled_dot_product_attention(q, k, v)
/tmp/ipykernel_571/847575019.py:36: UserWarning: cuDNN attention kernel not used because: (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:1244.)
  f = lambda: F.scaled_dot_product_attention(q, k, v)
/tmp/ipykernel_571/847575019.py:36: UserWarning: cuDNN attention has been runtime disabled. (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:922.)
  f = lambda: F.scaled_dot_product_attention(q, k, v)
  
```