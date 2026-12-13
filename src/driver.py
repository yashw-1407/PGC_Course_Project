"""Launch CUDA C++ in PyTorch's active CUDA context, without building a C++ extension."""

import ctypes as C
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

P = C.c_void_p
I = C.c_int
S = C.c_char_p
src = Path(__file__).parent.parent / "cuda" / "kernels.cu"


def check(code):
    if code:
        raise RuntimeError("CUDA driver status " + str(code))


def compile_ptx(torch, arch):
    paths = [
        Path(torch.__file__).parent / "lib",
        Path(sys.prefix) / "Lib/site-packages/nvidia/cuda_nvrtc/bin",
        Path(os.getenv("CUDA_PATH", "missing")) / "bin",
        Path(os.getenv("CUDA_PATH", "missing")) / "bin/x64",
    ]
    paths += list(Path(torch.__file__).parent.parent.glob("nvidia/*/lib"))
    paths += [Path(q) for q in os.getenv("PATH", "").split(os.pathsep) if q]
    errors = []
    libs = []
    for path in paths:
        for f in path.glob("nvrtc64*.dll" if os.name == "nt" else "libnvrtc.so*"):
            if "builtins" not in f.name:
                libs.append(str(f.resolve()))
    if os.name != "nt":
        libs += ["libnvrtc.so", "libnvrtc.so.12"]
    for lib in dict.fromkeys(libs):
        try:
            rt = C.CDLL(lib)
            prog = P()

            def ok(r):
                if r:
                    raise RuntimeError("NVRTC status " + str(r))

            ok(
                rt.nvrtcCreateProgram(
                    C.byref(prog), src.read_bytes(), b"kernels.cu", 0, None, None
                )
            )
            try:
                opts = (S * 1)(("--gpu-architecture=" + arch).encode())
                err = rt.nvrtcCompileProgram(prog, 1, opts)
                n = C.c_size_t()
                if err:
                    rt.nvrtcGetProgramLogSize(prog, C.byref(n))
                    log = C.create_string_buffer(n.value)
                    rt.nvrtcGetProgramLog(prog, log)
                    raise RuntimeError(log.value.decode(errors="replace"))
                ok(rt.nvrtcGetPTXSize(prog, C.byref(n)))
                buf = C.create_string_buffer(n.value)
                ok(rt.nvrtcGetPTX(prog, buf))
                print("CUDA compiler:", Path(lib).name, arch)
                return buf.raw
            finally:
                rt.nvrtcDestroyProgram(C.byref(prog))
        except (OSError, RuntimeError, AttributeError) as e:
            errors.append(str(e))
    if shutil.which("nvcc"):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "kernel.ptx"
            subprocess.run(
                ["nvcc", "--ptx", "-arch=" + arch, str(src), "-o", str(target)],
                check=True,
            )
            print("Compiler: nvcc", arch)
            return target.read_bytes()
    raise RuntimeError(
        "No working NVRTC or nvcc. Use CUDA PyTorch wheel or CUDA Toolkit. "
        + str(errors)
    )


class Engine:
    def __init__(self, torch):
        self.t = torch
        self.lib = C.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self.mod = P()
        major, minor = torch.cuda.get_device_capability()
        ptx = compile_ptx(torch, f"compute_{major}{minor}")
        check(self.lib.cuModuleLoadData(C.byref(self.mod), S(ptx)))
        self.func = {}
        for name in ["direct", "activate", "tiled"]:
            f = P()
            check(self.lib.cuModuleGetFunction(C.byref(f), self.mod, name.encode()))
            self.func[name] = f

    def launch(self, name, grid, block, shared, args):
        ptrs = (P * len(args))(*(C.addressof(x) for x in args))
        check(
            self.lib.cuLaunchKernel(
                self.func[name],
                *grid,
                *block,
                shared,
                P(self.t.cuda.current_stream().cuda_stream),
                ptrs,
                None,
            )
        )

    def run(self, kind, x, w, b, stride):
        n, c, h, k = x.shape
        assert n == 1 and h == k and h % stride == 0 and stride in (1, 2)
        assert w.shape == (c, 1, 3, 3) and b.shape == (c,)
        assert all(
            t.is_contiguous()
            and t.dtype == self.t.float32
            and t.is_cuda
            and t.device == x.device
            for t in (x, w, b)
        )
        d = h // stride
        y = x.new_empty((1, c, d, d))
        a = [P(t.data_ptr()) for t in (x, w, b, y)] + [I(h), I(stride)]
        B, A = (16, 16) if kind == "tile16" else (32, 8)
        grid = ((d + B - 1) // B, (d + A - 1) // A, c)
        if kind.startswith("tile"):
            self.launch(
                "tiled",
                grid,
                (B, A, 1),
                4 * ((B - 1) * stride + 3) * ((A - 1) * stride + 3),
                a,
            )
        else:
            self.launch(
                "direct",
                grid,
                (B, A, 1),
                0,
                a + [I(int(kind == "fused")), I(int(kind == "column"))],
            )
            if kind in ("separate", "column"):
                self.launch(
                    "activate",
                    ((y.numel() + 255) // 256, 1, 1),
                    (256, 1, 1),
                    0,
                    [P(y.data_ptr()), I(y.numel())],
                )
        return y
