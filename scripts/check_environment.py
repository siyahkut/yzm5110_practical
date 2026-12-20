import sys
import platform
import torch

print("=" * 50)
print("5SAssist - Environment Check")
print("=" * 50)

print("Python:", sys.version)
print("OS:", platform.system())
print("PyTorch:", torch.__version__)
print("CUDA Runtime:", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():

    device = torch.device("cuda:0")

    properties = torch.cuda.get_device_properties(0)

    print("GPU:", properties.name)
    print("Compute Capability:",
          torch.cuda.get_device_capability(0))

    free, total = torch.cuda.mem_get_info()

    print(f"Total VRAM: {total / 1024**3:.2f} GB")
    print(f"Free VRAM: {free / 1024**3:.2f} GB")

    print("Supported architectures:",
          torch.cuda.get_arch_list())

    # GPU üzerinde matris çarpımı
    a = torch.rand(1024, 1024, device=device)
    b = torch.rand(1024, 1024, device=device)

    c = torch.matmul(a, b)

    torch.cuda.synchronize()

    print("Tensor Shape:", c.shape)
    print("Tensor Device:", c.device)
    print("GPU Test: SUCCESS")

else:
    print("GPU Test: FAILED")

print("=" * 50)