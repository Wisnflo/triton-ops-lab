#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

// Minimal CUDA Driver API ABI definitions (avoids build-time <cuda.h> dependency).
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;

static constexpr CUresult CUDA_SUCCESS = 0;
static constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;

typedef CUresult (*fn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*fn_cuFuncSetAttribute)(CUfunction, int, int);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);
typedef CUresult (*fn_cuGetErrorString)(CUresult, const char**);
typedef CUresult (*fn_cuCtxGetCurrent)(CUcontext*);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRelease)(CUdevice);

struct CudaDriverApi {
  void* handle = nullptr;
  fn_cuModuleLoadData cuModuleLoadData = nullptr;
  fn_cuModuleUnload cuModuleUnload = nullptr;
  fn_cuModuleGetFunction cuModuleGetFunction = nullptr;
  fn_cuFuncSetAttribute cuFuncSetAttribute = nullptr;
  fn_cuLaunchKernel cuLaunchKernel = nullptr;
  fn_cuGetErrorString cuGetErrorString = nullptr;
  fn_cuCtxGetCurrent cuCtxGetCurrent = nullptr;
  fn_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
  fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain = nullptr;
  fn_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease = nullptr;
  bool loaded = false;
  std::string error;

  bool ensure_loaded() {
    if (loaded) return true;
    handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!handle) {
      handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_GLOBAL);
    }
    if (!handle) {
      error = std::string("dlopen(libcuda.so.1) failed: ") + (dlerror() ? dlerror() : "unknown");
      return false;
    }
    cuModuleLoadData = reinterpret_cast<fn_cuModuleLoadData>(dlsym(handle, "cuModuleLoadData"));
    cuModuleUnload = reinterpret_cast<fn_cuModuleUnload>(dlsym(handle, "cuModuleUnload"));
    cuModuleGetFunction = reinterpret_cast<fn_cuModuleGetFunction>(dlsym(handle, "cuModuleGetFunction"));
    cuFuncSetAttribute = reinterpret_cast<fn_cuFuncSetAttribute>(dlsym(handle, "cuFuncSetAttribute"));
    cuLaunchKernel = reinterpret_cast<fn_cuLaunchKernel>(dlsym(handle, "cuLaunchKernel"));
    cuGetErrorString = reinterpret_cast<fn_cuGetErrorString>(dlsym(handle, "cuGetErrorString"));
    cuCtxGetCurrent = reinterpret_cast<fn_cuCtxGetCurrent>(dlsym(handle, "cuCtxGetCurrent"));
    cuCtxSetCurrent = reinterpret_cast<fn_cuCtxSetCurrent>(dlsym(handle, "cuCtxSetCurrent"));
    cuDevicePrimaryCtxRetain =
        reinterpret_cast<fn_cuDevicePrimaryCtxRetain>(dlsym(handle, "cuDevicePrimaryCtxRetain"));
    cuDevicePrimaryCtxRelease =
        reinterpret_cast<fn_cuDevicePrimaryCtxRelease>(dlsym(handle, "cuDevicePrimaryCtxRelease"));
    if (!cuModuleLoadData || !cuModuleUnload || !cuModuleGetFunction ||
        !cuFuncSetAttribute || !cuLaunchKernel) {
      error = "Failed to resolve required CUDA Driver API symbols from libcuda";
      return false;
    }
    loaded = true;
    return true;
  }

  void set_cuda_error(const char* op, CUresult res) {
    const char* msg = "unknown CUDA driver error";
    if (cuGetErrorString) {
      cuGetErrorString(res, &msg);
    }
    PyErr_Format(PyExc_RuntimeError, "%s failed with CUresult=%d (%s)", op, res, msg ? msg : "");
  }
};

static CudaDriverApi g_cuda;

static PyObject* g_str_data_ptr = nullptr;
static PyObject* g_str_dtype = nullptr;

struct ScopedCudaContext {
  CUcontext prev = nullptr;
  bool switched = false;

  explicit ScopedCudaContext(CUcontext target) {
    if (target && g_cuda.cuCtxGetCurrent && g_cuda.cuCtxSetCurrent) {
      CUresult rc = g_cuda.cuCtxGetCurrent(&prev);
      if (rc == CUDA_SUCCESS && prev != target) {
        if (g_cuda.cuCtxSetCurrent(target) == CUDA_SUCCESS) {
          switched = true;
        }
      }
    }
  }

  ~ScopedCudaContext() {
    if (switched && g_cuda.cuCtxSetCurrent) {
      g_cuda.cuCtxSetCurrent(prev);
    }
  }
};

typedef struct {
  PyObject_HEAD
  CUcontext ctx;
  int device_id;
  bool owns_primary_ctx;
  CUmodule mod;
  CUfunction func;
  unsigned int gx, gy, gz;
  unsigned int bx, by, bz;
  unsigned int shared_bytes;
  int out_slot;
  PyObject* keepalive;
  Py_ssize_t fast_expected_nargs;
  std::vector<uint64_t>* arg_slots;
  std::vector<void*>* arg_ptrs;
  std::vector<int>* fast_arg_idx;
  std::vector<uint8_t>* fast_arg_kind;
  std::vector<int>* fast_eq1_idx;
  std::vector<PyObject*>* fast_arg_dtype;
} CubinKernelObject;

static void clear_fast_arg_dtypes(std::vector<PyObject*>* vec) {
  if (!vec) return;
  for (PyObject* dt : *vec) {
    Py_XDECREF(dt);
  }
  delete vec;
}

static void CubinKernel_dealloc(CubinKernelObject* self) {
  if (self->mod && g_cuda.loaded && g_cuda.cuModuleUnload) {
    ScopedCudaContext ctx_guard(self->ctx);
    CUresult res = g_cuda.cuModuleUnload(self->mod);
    (void)res;
    self->mod = nullptr;
  }
  if (self->owns_primary_ctx && self->device_id >= 0 && g_cuda.loaded &&
      g_cuda.cuDevicePrimaryCtxRelease) {
    CUresult res = g_cuda.cuDevicePrimaryCtxRelease(static_cast<CUdevice>(self->device_id));
    (void)res;
    self->owns_primary_ctx = false;
  }
  self->ctx = nullptr;
  Py_XDECREF(self->keepalive);
  self->keepalive = nullptr;
  delete self->arg_slots;
  delete self->arg_ptrs;
  delete self->fast_arg_idx;
  delete self->fast_arg_kind;
  delete self->fast_eq1_idx;
  clear_fast_arg_dtypes(self->fast_arg_dtype);
  self->arg_slots = nullptr;
  self->arg_ptrs = nullptr;
  self->fast_arg_idx = nullptr;
  self->fast_arg_kind = nullptr;
  self->fast_eq1_idx = nullptr;
  self->fast_arg_dtype = nullptr;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int CubinKernel_init(CubinKernelObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {
      "cubin", "func_name", "gx", "gy", "gz", "bx", "shared_bytes",
      "arg_slots_bytes", "out_slot", "device_id", nullptr};
  Py_buffer cubin_buf;
  const char* func_name = nullptr;
  unsigned int gx = 1, gy = 1, gz = 1, bx = 128, shared_bytes = 0;
  Py_buffer slots_buf;
  int out_slot = -1;
  int device_id = -1;

  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "y*sIIIIIy*i|i", const_cast<char**>(kwlist),
          &cubin_buf, &func_name, &gx, &gy, &gz, &bx, &shared_bytes,
          &slots_buf, &out_slot, &device_id)) {
    return -1;
  }

  if (!g_cuda.ensure_loaded()) {
    PyBuffer_Release(&cubin_buf);
    PyBuffer_Release(&slots_buf);
    PyErr_SetString(PyExc_RuntimeError, g_cuda.error.c_str());
    return -1;
  }

  if (slots_buf.len % 8 != 0) {
    PyBuffer_Release(&cubin_buf);
    PyBuffer_Release(&slots_buf);
    PyErr_SetString(PyExc_ValueError, "arg_slots_bytes length must be a multiple of 8");
    return -1;
  }

  const size_t n_slots = static_cast<size_t>(slots_buf.len / 8);
  if (out_slot >= 0 && static_cast<size_t>(out_slot) >= n_slots) {
    PyBuffer_Release(&cubin_buf);
    PyBuffer_Release(&slots_buf);
    PyErr_SetString(PyExc_ValueError, "out_slot out of range");
    return -1;
  }

  CUcontext target_ctx = nullptr;
  bool owns_ctx = false;
  if (device_id >= 0 && g_cuda.cuDevicePrimaryCtxRetain) {
    CUresult ctx_res =
        g_cuda.cuDevicePrimaryCtxRetain(&target_ctx, static_cast<CUdevice>(device_id));
    if (ctx_res != CUDA_SUCCESS) {
      PyBuffer_Release(&cubin_buf);
      PyBuffer_Release(&slots_buf);
      g_cuda.set_cuda_error("cuDevicePrimaryCtxRetain", ctx_res);
      return -1;
    }
    owns_ctx = true;
  } else if (g_cuda.cuCtxGetCurrent) {
    g_cuda.cuCtxGetCurrent(&target_ctx);
  }

  CUmodule mod = nullptr;
  CUfunction func = nullptr;
  {
    ScopedCudaContext ctx_guard(target_ctx);
    CUresult res = g_cuda.cuModuleLoadData(&mod, cubin_buf.buf);
    PyBuffer_Release(&cubin_buf);
    if (res != CUDA_SUCCESS) {
      PyBuffer_Release(&slots_buf);
      if (owns_ctx && g_cuda.cuDevicePrimaryCtxRelease) {
        g_cuda.cuDevicePrimaryCtxRelease(static_cast<CUdevice>(device_id));
      }
      g_cuda.set_cuda_error("cuModuleLoadData", res);
      return -1;
    }

    res = g_cuda.cuModuleGetFunction(&func, mod, func_name);
    if (res != CUDA_SUCCESS) {
      g_cuda.cuModuleUnload(mod);
      PyBuffer_Release(&slots_buf);
      if (owns_ctx && g_cuda.cuDevicePrimaryCtxRelease) {
        g_cuda.cuDevicePrimaryCtxRelease(static_cast<CUdevice>(device_id));
      }
      g_cuda.set_cuda_error("cuModuleGetFunction", res);
      return -1;
    }

    if (shared_bytes > 49152) {
      res = g_cuda.cuFuncSetAttribute(
          func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(shared_bytes));
      if (res != CUDA_SUCCESS) {
        g_cuda.cuModuleUnload(mod);
        PyBuffer_Release(&slots_buf);
        if (owns_ctx && g_cuda.cuDevicePrimaryCtxRelease) {
          g_cuda.cuDevicePrimaryCtxRelease(static_cast<CUdevice>(device_id));
        }
        g_cuda.set_cuda_error("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)", res);
        return -1;
      }
    }
  }

  self->ctx = target_ctx;
  self->device_id = device_id;
  self->owns_primary_ctx = owns_ctx;
  self->mod = mod;
  self->func = func;
  self->gx = gx;
  self->gy = gy;
  self->gz = gz;
  self->bx = bx;
  self->by = 1;
  self->bz = 1;
  self->shared_bytes = shared_bytes;
  self->out_slot = out_slot;
  self->keepalive = nullptr;
  self->fast_expected_nargs = -1;

  self->arg_slots = new std::vector<uint64_t>(n_slots);
  if (n_slots > 0) {
    std::memcpy(self->arg_slots->data(), slots_buf.buf, static_cast<size_t>(slots_buf.len));
  }
  PyBuffer_Release(&slots_buf);

  self->arg_ptrs = new std::vector<void*>(n_slots);
  for (size_t i = 0; i < n_slots; ++i) {
    (*self->arg_ptrs)[i] = &((*self->arg_slots)[i]);
  }
  self->fast_arg_idx = nullptr;
  self->fast_arg_kind = nullptr;
  self->fast_eq1_idx = nullptr;
  self->fast_arg_dtype = nullptr;
  return 0;
}

static inline CUresult launch_kernel_raw(CubinKernelObject* k, CUstream stream) {
  ScopedCudaContext ctx_guard(k->ctx);
  return g_cuda.cuLaunchKernel(
      k->func,
      k->gx, k->gy, k->gz,
      k->bx, k->by, k->bz,
      k->shared_bytes,
      stream,
      k->arg_ptrs->empty() ? nullptr : k->arg_ptrs->data(),
      nullptr);
}

static inline bool py_to_u64_bits(PyObject* obj, uint64_t* out) {
  unsigned long long val = PyLong_AsUnsignedLongLongMask(obj);
  if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return false;
  }
  *out = static_cast<uint64_t>(val);
  return true;
}

static bool apply_slot_updates(CubinKernelObject* k, PyObject* slot_indices, PyObject* values) {
  if (PyTuple_CheckExact(slot_indices) && PyTuple_CheckExact(values)) {
    const Py_ssize_t n = PyTuple_GET_SIZE(slot_indices);
    if (PyTuple_GET_SIZE(values) != n) {
      PyErr_SetString(PyExc_ValueError, "slot_indices and values must have the same length");
      return false;
    }
    const size_t n_slots = k->arg_slots->size();
    uint64_t* slot_data = k->arg_slots->data();
    for (Py_ssize_t i = 0; i < n; ++i) {
      long slot = PyLong_AsLong(PyTuple_GET_ITEM(slot_indices, i));
      if (slot == -1 && PyErr_Occurred()) return false;
      if (slot < 0 || static_cast<size_t>(slot) >= n_slots) {
        PyErr_Format(PyExc_IndexError, "slot index %ld out of range (num_slots=%zu)", slot, n_slots);
        return false;
      }
      uint64_t val = 0;
      if (!py_to_u64_bits(PyTuple_GET_ITEM(values, i), &val)) return false;
      slot_data[static_cast<size_t>(slot)] = val;
    }
    return true;
  }
  PyObject* idx_fast = PySequence_Fast(slot_indices, "slot_indices must be a sequence");
  if (!idx_fast) return false;
  PyObject* val_fast = PySequence_Fast(values, "values must be a sequence");
  if (!val_fast) {
    Py_DECREF(idx_fast);
    return false;
  }
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(idx_fast);
  if (PySequence_Fast_GET_SIZE(val_fast) != n) {
    Py_DECREF(idx_fast);
    Py_DECREF(val_fast);
    PyErr_SetString(PyExc_ValueError, "slot_indices and values must have the same length");
    return false;
  }
  const size_t n_slots = k->arg_slots->size();
  uint64_t* slot_data = k->arg_slots->data();
  for (Py_ssize_t i = 0; i < n; ++i) {
    long slot = PyLong_AsLong(PySequence_Fast_GET_ITEM(idx_fast, i));
    if (slot == -1 && PyErr_Occurred()) {
      Py_DECREF(idx_fast);
      Py_DECREF(val_fast);
      return false;
    }
    if (slot < 0 || static_cast<size_t>(slot) >= n_slots) {
      Py_DECREF(idx_fast);
      Py_DECREF(val_fast);
      PyErr_Format(PyExc_IndexError, "slot index %ld out of range (num_slots=%zu)", slot, n_slots);
      return false;
    }
    uint64_t val = 0;
    if (!py_to_u64_bits(PySequence_Fast_GET_ITEM(val_fast, i), &val)) {
      Py_DECREF(idx_fast);
      Py_DECREF(val_fast);
      return false;
    }
    slot_data[static_cast<size_t>(slot)] = val;
  }
  Py_DECREF(idx_fast);
  Py_DECREF(val_fast);
  return true;
}

static PyObject* CubinKernel_launch_fixed(CubinKernelObject* self, PyObject* stream_obj) {
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(stream_obj);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUresult res = launch_kernel_raw(self, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val)));
  if (res != CUDA_SUCCESS) {
    g_cuda.set_cuda_error("cuLaunchKernel", res);
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_launch_with_out(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(PyExc_TypeError, "launch_with_out expects (out_ptr, stream_ptr)");
    return nullptr;
  }
  if (self->out_slot < 0) {
    PyErr_SetString(PyExc_ValueError, "Kernel was not bound with an out_slot");
    return nullptr;
  }
  unsigned long long out_ptr = PyLong_AsUnsignedLongLong(args[0]);
  if (out_ptr == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[1]);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  (*self->arg_slots)[static_cast<size_t>(self->out_slot)] = static_cast<uint64_t>(out_ptr);
  CUresult res = launch_kernel_raw(self, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val)));
  if (res != CUDA_SUCCESS) {
    g_cuda.set_cuda_error("cuLaunchKernel", res);
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_update_ptrs(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(PyExc_TypeError, "update_ptrs expects (slot_indices, u64_values)");
    return nullptr;
  }
  if (!apply_slot_updates(self, args[0], args[1])) {
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_set_grid(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 3) {
    PyErr_SetString(PyExc_TypeError, "set_grid expects (gx, gy, gz)");
    return nullptr;
  }
  unsigned long gx = PyLong_AsUnsignedLong(args[0]);
  unsigned long gy = PyLong_AsUnsignedLong(args[1]);
  unsigned long gz = PyLong_AsUnsignedLong(args[2]);
  if (PyErr_Occurred()) return nullptr;
  self->gx = static_cast<unsigned int>(gx);
  self->gy = static_cast<unsigned int>(gy);
  self->gz = static_cast<unsigned int>(gz);
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_launch_with_ptrs(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 3) {
    PyErr_SetString(
        PyExc_TypeError, "launch_with_ptrs expects (slot_indices, u64_values, stream_ptr)");
    return nullptr;
  }
  if (!apply_slot_updates(self, args[0], args[1])) {
    return nullptr;
  }
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[2]);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUresult res = launch_kernel_raw(self, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val)));
  if (res != CUDA_SUCCESS) {
    g_cuda.set_cuda_error("cuLaunchKernel(launch_with_ptrs)", res);
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_launch_grid_ptrs(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 6) {
    PyErr_SetString(
        PyExc_TypeError,
        "launch_grid_ptrs expects (gx, gy, gz, slot_indices, u64_values, stream_ptr)");
    return nullptr;
  }
  unsigned long gx = PyLong_AsUnsignedLong(args[0]);
  unsigned long gy = PyLong_AsUnsignedLong(args[1]);
  unsigned long gz = PyLong_AsUnsignedLong(args[2]);
  if (PyErr_Occurred()) return nullptr;
  self->gx = static_cast<unsigned int>(gx);
  self->gy = static_cast<unsigned int>(gy);
  self->gz = static_cast<unsigned int>(gz);
  if (!apply_slot_updates(self, args[3], args[4])) {
    return nullptr;
  }
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[5]);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUresult res = launch_kernel_raw(self, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val)));
  if (res != CUDA_SUCCESS) {
    g_cuda.set_cuda_error("cuLaunchKernel(launch_grid_ptrs)", res);
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_set_keepalive(CubinKernelObject* self, PyObject* obj) {
  Py_XINCREF(obj);
  Py_XDECREF(self->keepalive);
  self->keepalive = obj;
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_set_fast_meta(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs < 3 || nargs > 5) {
    PyErr_SetString(
        PyExc_TypeError,
        "set_fast_meta expects (arg_indices, arg_kinds, eq1_indices[, expected_nargs[, arg_dtypes]])");
    return nullptr;
  }
  PyObject* idx_seq = PySequence_Fast(args[0], "arg_indices must be a sequence");
  if (!idx_seq) return nullptr;
  PyObject* kind_seq = PySequence_Fast(args[1], "arg_kinds must be a sequence");
  if (!kind_seq) {
    Py_DECREF(idx_seq);
    return nullptr;
  }
  PyObject* eq1_seq = PySequence_Fast(args[2], "eq1_indices must be a sequence");
  if (!eq1_seq) {
    Py_DECREF(idx_seq);
    Py_DECREF(kind_seq);
    return nullptr;
  }
  Py_ssize_t expected_nargs = -1;
  if (nargs >= 4 && args[3] != Py_None) {
    expected_nargs = PyLong_AsSsize_t(args[3]);
    if (expected_nargs == -1 && PyErr_Occurred()) {
      Py_DECREF(idx_seq);
      Py_DECREF(kind_seq);
      Py_DECREF(eq1_seq);
      return nullptr;
    }
    if (expected_nargs < 0) {
      Py_DECREF(idx_seq);
      Py_DECREF(kind_seq);
      Py_DECREF(eq1_seq);
      PyErr_SetString(PyExc_ValueError, "expected_nargs must be non-negative");
      return nullptr;
    }
  }
  PyObject* dtype_seq = nullptr;
  if (nargs >= 5 && args[4] != Py_None) {
    dtype_seq = PySequence_Fast(args[4], "arg_dtypes must be a sequence");
    if (!dtype_seq) {
      Py_DECREF(idx_seq);
      Py_DECREF(kind_seq);
      Py_DECREF(eq1_seq);
      return nullptr;
    }
  }
  const Py_ssize_t n_rt = PySequence_Fast_GET_SIZE(idx_seq);
  if (PySequence_Fast_GET_SIZE(kind_seq) != n_rt ||
      static_cast<size_t>(n_rt) > self->arg_slots->size() ||
      (dtype_seq && PySequence_Fast_GET_SIZE(dtype_seq) != n_rt)) {
    Py_DECREF(idx_seq);
    Py_DECREF(kind_seq);
    Py_DECREF(eq1_seq);
    Py_XDECREF(dtype_seq);
    PyErr_SetString(
        PyExc_ValueError, "arg_indices/arg_kinds/arg_dtypes length mismatch or exceeds num_slots");
    return nullptr;
  }
  auto* new_idx = new std::vector<int>(static_cast<size_t>(n_rt));
  auto* new_kind = new std::vector<uint8_t>(static_cast<size_t>(n_rt));
  for (Py_ssize_t i = 0; i < n_rt; ++i) {
    long a_i = PyLong_AsLong(PySequence_Fast_GET_ITEM(idx_seq, i));
    long k_i = PyLong_AsLong(PySequence_Fast_GET_ITEM(kind_seq, i));
    if (PyErr_Occurred() || a_i < 0 || (expected_nargs >= 0 && a_i >= expected_nargs)) {
      if (!PyErr_Occurred()) {
        PyErr_Format(PyExc_IndexError, "arg index %ld out of bounds", a_i);
      }
      delete new_idx;
      delete new_kind;
      Py_DECREF(idx_seq);
      Py_DECREF(kind_seq);
      Py_DECREF(eq1_seq);
      Py_XDECREF(dtype_seq);
      return nullptr;
    }
    (*new_idx)[static_cast<size_t>(i)] = static_cast<int>(a_i);
    (*new_kind)[static_cast<size_t>(i)] = static_cast<uint8_t>(k_i);
  }
  const Py_ssize_t n_eq1 = PySequence_Fast_GET_SIZE(eq1_seq);
  auto* new_eq1 = new std::vector<int>(static_cast<size_t>(n_eq1));
  for (Py_ssize_t i = 0; i < n_eq1; ++i) {
    long e_i = PyLong_AsLong(PySequence_Fast_GET_ITEM(eq1_seq, i));
    if (PyErr_Occurred() || e_i < 0 || (expected_nargs >= 0 && e_i >= expected_nargs)) {
      if (!PyErr_Occurred()) {
        PyErr_Format(PyExc_IndexError, "eq1 index %ld out of bounds", e_i);
      }
      delete new_idx;
      delete new_kind;
      delete new_eq1;
      Py_DECREF(idx_seq);
      Py_DECREF(kind_seq);
      Py_DECREF(eq1_seq);
      Py_XDECREF(dtype_seq);
      return nullptr;
    }
    (*new_eq1)[static_cast<size_t>(i)] = static_cast<int>(e_i);
  }
  std::vector<PyObject*>* new_dtypes = nullptr;
  if (dtype_seq) {
    new_dtypes = new std::vector<PyObject*>(static_cast<size_t>(n_rt), nullptr);
    for (Py_ssize_t i = 0; i < n_rt; ++i) {
      PyObject* dt = PySequence_Fast_GET_ITEM(dtype_seq, i);
      if (dt != Py_None) {
        Py_INCREF(dt);
        (*new_dtypes)[static_cast<size_t>(i)] = dt;
      }
    }
  }
  Py_DECREF(idx_seq);
  Py_DECREF(kind_seq);
  Py_DECREF(eq1_seq);
  Py_XDECREF(dtype_seq);
  delete self->fast_arg_idx;
  delete self->fast_arg_kind;
  delete self->fast_eq1_idx;
  clear_fast_arg_dtypes(self->fast_arg_dtype);
  self->fast_arg_idx = new_idx;
  self->fast_arg_kind = new_kind;
  self->fast_eq1_idx = new_eq1;
  self->fast_arg_dtype = new_dtypes;
  self->fast_expected_nargs = expected_nargs;
  Py_RETURN_NONE;
}

static PyObject* CubinKernel_fast_dispatch(
    CubinKernelObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 5) {
    PyErr_SetString(
        PyExc_TypeError, "fast_dispatch expects (gx, gy, gz, full_args_tuple, stream_ptr)");
    return nullptr;
  }
  if (!self->fast_arg_idx || !self->fast_arg_kind || !self->fast_eq1_idx) {
    PyErr_SetString(PyExc_RuntimeError, "set_fast_meta must be called before fast_dispatch");
    return nullptr;
  }
  PyObject* full_args = args[3];
  if (!PyTuple_CheckExact(full_args)) {
    PyErr_SetString(PyExc_TypeError, "full_args_tuple must be a tuple");
    return nullptr;
  }
  const Py_ssize_t tuple_len = PyTuple_GET_SIZE(full_args);
  if (self->fast_expected_nargs >= 0 && tuple_len != self->fast_expected_nargs) {
    Py_RETURN_FALSE;
  }
  // 1. Check equal_to_1 specializations
  const auto& eq1 = *self->fast_eq1_idx;
  for (size_t i = 0; i < eq1.size(); ++i) {
    const Py_ssize_t pos = static_cast<Py_ssize_t>(eq1[i]);
    if (pos < 0 || pos >= tuple_len) {
      Py_RETURN_FALSE;
    }
    PyObject* item = PyTuple_GET_ITEM(full_args, pos);
    long v = PyLong_AsLong(item);
    if (v == -1 && PyErr_Occurred()) {
      PyErr_Clear();
      Py_RETURN_FALSE;
    }
    if (v != 1) {
      Py_RETURN_FALSE;
    }
  }
  // 2. Pack runtime slots & verify dtype / align16 (0x80) / div16 (0x40) / int32 range (0x20/0x10)
  const auto& arg_idx = *self->fast_arg_idx;
  const auto& kinds = *self->fast_arg_kind;
  const std::vector<PyObject*>* dtypes = self->fast_arg_dtype;
  const size_t n_rt = arg_idx.size();
  uint64_t* slot_data = self->arg_slots->data();
  for (size_t s = 0; s < n_rt; ++s) {
    const Py_ssize_t pos = static_cast<Py_ssize_t>(arg_idx[s]);
    if (pos < 0 || pos >= tuple_len) {
      Py_RETURN_FALSE;
    }
    PyObject* item = PyTuple_GET_ITEM(full_args, pos);
    const uint8_t raw_k = kinds[s];
    const uint8_t base_k = raw_k & 0x0F;
    if (base_k == 0) {
      if (dtypes && (*dtypes)[s] != nullptr) {
        PyObject* dt = PyObject_GetAttr(item, g_str_dtype);
        if (!dt) {
          PyErr_Clear();
          Py_RETURN_FALSE;
        }
        const bool match = (dt == (*dtypes)[s]);
        Py_DECREF(dt);
        if (!match) {
          Py_RETURN_FALSE;
        }
      }
      PyObject* ptr_obj = PyObject_CallMethodNoArgs(item, g_str_data_ptr);
      if (!ptr_obj) return nullptr;
      unsigned long long ptr = PyLong_AsUnsignedLongLong(ptr_obj);
      Py_DECREF(ptr_obj);
      if (ptr == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return nullptr;
      if ((raw_k & 0x80) && ((ptr & 15ULL) != 0ULL)) {
        Py_RETURN_FALSE;
      }
      slot_data[s] = static_cast<uint64_t>(ptr);
    } else if (base_k == 1) {
      if (raw_k & 0x30) {
        int overflow = 0;
        long long sv = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (sv == -1 && PyErr_Occurred()) return nullptr;
        if (overflow != 0) {
          Py_RETURN_FALSE;
        }
        if ((raw_k & 0x20) && (sv < -2147483648LL || sv > 2147483647LL)) {
          Py_RETURN_FALSE;
        }
        if ((raw_k & 0x10) && (sv < 0LL || sv > 4294967295LL)) {
          Py_RETURN_FALSE;
        }
      }
      unsigned long long v = PyLong_AsUnsignedLongLongMask(item);
      if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return nullptr;
      if ((raw_k & 0x40) && ((v & 15ULL) != 0ULL)) {
        Py_RETURN_FALSE;
      }
      slot_data[s] = static_cast<uint64_t>(v);
    } else if (base_k == 2) {
      double d = PyFloat_AsDouble(item);
      if (d == -1.0 && PyErr_Occurred()) return nullptr;
      float f = static_cast<float>(d);
      uint32_t bits = 0;
      std::memcpy(&bits, &f, sizeof(bits));
      slot_data[s] = static_cast<uint64_t>(bits);
    } else {
      double d = PyFloat_AsDouble(item);
      if (d == -1.0 && PyErr_Occurred()) return nullptr;
      uint64_t bits = 0;
      std::memcpy(&bits, &d, sizeof(bits));
      slot_data[s] = bits;
    }
  }
  unsigned long gx = PyLong_AsUnsignedLong(args[0]);
  unsigned long gy = PyLong_AsUnsignedLong(args[1]);
  unsigned long gz = PyLong_AsUnsignedLong(args[2]);
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[4]);
  if (PyErr_Occurred()) return nullptr;
  self->gx = static_cast<unsigned int>(gx);
  self->gy = static_cast<unsigned int>(gy);
  self->gz = static_cast<unsigned int>(gz);
  CUresult res = launch_kernel_raw(self, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val)));
  if (res != CUDA_SUCCESS) {
    g_cuda.set_cuda_error("cuLaunchKernel(fast_dispatch)", res);
    return nullptr;
  }
  Py_RETURN_TRUE;
}

static PyMethodDef CubinKernel_methods[] = {
    {"launch_fixed", reinterpret_cast<PyCFunction>(CubinKernel_launch_fixed), METH_O,
     "Launch kernel with pre-bound fixed arguments on the given CUstream pointer."},
    {"launch_with_out", reinterpret_cast<PyCFunction>(CubinKernel_launch_with_out), METH_FASTCALL,
     "Update output pointer slot and launch kernel on the given CUstream pointer."},
    {"update_ptrs", reinterpret_cast<PyCFunction>(CubinKernel_update_ptrs), METH_FASTCALL,
     "Update multiple 64-bit pointer/scalar argument slots in place."},
    {"set_grid", reinterpret_cast<PyCFunction>(CubinKernel_set_grid), METH_FASTCALL,
     "Update (gx, gy, gz) launch grid dimensions in place."},
    {"launch_with_ptrs", reinterpret_cast<PyCFunction>(CubinKernel_launch_with_ptrs), METH_FASTCALL,
     "Update multiple argument slots in place and launch kernel in one C++ call."},
    {"launch_grid_ptrs", reinterpret_cast<PyCFunction>(CubinKernel_launch_grid_ptrs), METH_FASTCALL,
     "Update (gx, gy, gz) grid + argument slots in place and launch kernel in one C++ call."},
    {"set_keepalive", reinterpret_cast<PyCFunction>(CubinKernel_set_keepalive), METH_O,
     "Attach a Python keepalive object (e.g. Triton scratch tensors) to the CubinKernel lifetime."},
    {"set_fast_meta", reinterpret_cast<PyCFunction>(CubinKernel_set_fast_meta), METH_FASTCALL,
     "Register (arg_indices, arg_kinds, eq1_indices[, expected_nargs[, arg_dtypes]]) for fast_dispatch."},
    {"fast_dispatch", reinterpret_cast<PyCFunction>(CubinKernel_fast_dispatch), METH_FASTCALL,
     "Verify bounds, dtypes, and specializations, extract runtime args, and launch in C++."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject CubinKernelType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_cpp_cubin_launcher.CubinKernel",
    sizeof(CubinKernelObject),
    0,
    reinterpret_cast<destructor>(CubinKernel_dealloc),
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT,
    "Pre-bound CUDA Driver API CUBIN kernel launcher (v2: in-place multi-ptr/grid updates).",
    0, 0, 0, 0, 0, 0,
    CubinKernel_methods,
    0, 0, 0, 0, 0, 0, 0,
    reinterpret_cast<initproc>(CubinKernel_init),
    0,
    PyType_GenericNew,
};

typedef struct {
  PyObject_HEAD
  std::vector<CubinKernelObject*>* kernels;
} CubinSequenceObject;

static void CubinSequence_dealloc(CubinSequenceObject* self) {
  if (self->kernels) {
    for (CubinKernelObject* k : *self->kernels) {
      Py_XDECREF(k);
    }
    delete self->kernels;
    self->kernels = nullptr;
  }
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int CubinSequence_init(CubinSequenceObject* self, PyObject* args, PyObject* kwds) {
  PyObject* seq_obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &seq_obj)) {
    return -1;
  }
  PyObject* fast = PySequence_Fast(seq_obj, "CubinSequence expects a sequence of CubinKernel");
  if (!fast) return -1;

  const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  auto* vec = new std::vector<CubinKernelObject*>();
  vec->reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
    if (!PyObject_TypeCheck(item, &CubinKernelType)) {
      Py_DECREF(fast);
      for (CubinKernelObject* k : *vec) Py_XDECREF(k);
      delete vec;
      PyErr_SetString(PyExc_TypeError, "All elements of CubinSequence must be CubinKernel");
      return -1;
    }
    Py_INCREF(item);
    vec->push_back(reinterpret_cast<CubinKernelObject*>(item));
  }
  Py_DECREF(fast);
  self->kernels = vec;
  return 0;
}

static PyObject* CubinSequence_launch_all(CubinSequenceObject* self, PyObject* stream_obj) {
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(stream_obj);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val));
  for (CubinKernelObject* k : *self->kernels) {
    CUresult res = launch_kernel_raw(k, stream);
    if (res != CUDA_SUCCESS) {
      g_cuda.set_cuda_error("cuLaunchKernel(sequence)", res);
      return nullptr;
    }
  }
  Py_RETURN_NONE;
}

static PyObject* CubinSequence_launch_all_with_last_out(
    CubinSequenceObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(PyExc_TypeError, "launch_all_with_last_out expects (out_ptr, stream_ptr)");
    return nullptr;
  }
  if (!self->kernels || self->kernels->empty()) {
    Py_RETURN_NONE;
  }
  unsigned long long out_ptr = PyLong_AsUnsignedLongLong(args[0]);
  if (out_ptr == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[1]);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val));
  const size_t n = self->kernels->size();
  for (size_t i = 0; i + 1 < n; ++i) {
    CUresult res = launch_kernel_raw((*self->kernels)[i], stream);
    if (res != CUDA_SUCCESS) {
      g_cuda.set_cuda_error("cuLaunchKernel(sequence)", res);
      return nullptr;
    }
  }
  CubinKernelObject* last = (*self->kernels)[n - 1];
  if (last->out_slot < 0) {
    PyErr_SetString(PyExc_ValueError, "Last kernel in CubinSequence was not bound with an out_slot");
    return nullptr;
  }
  (*last->arg_slots)[static_cast<size_t>(last->out_slot)] = static_cast<uint64_t>(out_ptr);
  CUresult res = launch_kernel_raw(last, stream);
  if (res != CUDA_SUCCESS) {
    g_cuda.set_cuda_error("cuLaunchKernel(sequence_last)", res);
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* CubinSequence_launch_all_with_updates(
    CubinSequenceObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(
        PyExc_TypeError,
        "launch_all_with_updates expects (updates_seq[(k_idx, slot_idx, u64_val), ...], stream_ptr)");
    return nullptr;
  }
  if (!self->kernels || self->kernels->empty()) {
    Py_RETURN_NONE;
  }
  PyObject* upd_fast = PySequence_Fast(args[0], "updates must be a sequence of (k_idx, slot_idx, val)");
  if (!upd_fast) return nullptr;
  const Py_ssize_t m = PySequence_Fast_GET_SIZE(upd_fast);
  const size_t n_kernels = self->kernels->size();
  for (Py_ssize_t i = 0; i < m; ++i) {
    PyObject* item = PySequence_Fast_GET_ITEM(upd_fast, i);
    PyObject* triple = PySequence_Fast(item, "Each update must be a 3-tuple (k_idx, slot_idx, val)");
    if (!triple) {
      Py_DECREF(upd_fast);
      return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(triple) != 3) {
      Py_DECREF(triple);
      Py_DECREF(upd_fast);
      PyErr_SetString(PyExc_ValueError, "Each update must have exactly 3 elements");
      return nullptr;
    }
    long k_idx = PyLong_AsLong(PySequence_Fast_GET_ITEM(triple, 0));
    long slot_idx = PyLong_AsLong(PySequence_Fast_GET_ITEM(triple, 1));
    uint64_t val = 0;
    bool ok_val = py_to_u64_bits(PySequence_Fast_GET_ITEM(triple, 2), &val);
    Py_DECREF(triple);
    if (!ok_val || PyErr_Occurred()) {
      Py_DECREF(upd_fast);
      return nullptr;
    }
    if (k_idx < 0 || static_cast<size_t>(k_idx) >= n_kernels) {
      Py_DECREF(upd_fast);
      PyErr_Format(PyExc_IndexError, "kernel index %ld out of range", k_idx);
      return nullptr;
    }
    CubinKernelObject* k = (*self->kernels)[static_cast<size_t>(k_idx)];
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= k->arg_slots->size()) {
      Py_DECREF(upd_fast);
      PyErr_Format(PyExc_IndexError, "slot index %ld out of range for kernel %ld", slot_idx, k_idx);
      return nullptr;
    }
    (*k->arg_slots)[static_cast<size_t>(slot_idx)] = val;
  }
  Py_DECREF(upd_fast);

  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[1]);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val));
  for (CubinKernelObject* k : *self->kernels) {
    CUresult res = launch_kernel_raw(k, stream);
    if (res != CUDA_SUCCESS) {
      g_cuda.set_cuda_error("cuLaunchKernel(sequence_updates)", res);
      return nullptr;
    }
  }
  Py_RETURN_NONE;
}

static PyObject* CubinSequence_launch_all_with_grid_updates(
    CubinSequenceObject* self, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 3) {
    PyErr_SetString(
        PyExc_TypeError,
        "launch_all_with_grid_updates expects (grid_updates, slot_updates, stream_ptr)");
    return nullptr;
  }
  if (!self->kernels || self->kernels->empty()) {
    Py_RETURN_NONE;
  }
  const size_t n_kernels = self->kernels->size();

  PyObject* grid_fast = PySequence_Fast(args[0], "grid_updates must be a sequence");
  if (!grid_fast) return nullptr;
  const Py_ssize_t ng = PySequence_Fast_GET_SIZE(grid_fast);
  for (Py_ssize_t i = 0; i < ng; ++i) {
    PyObject* item = PySequence_Fast_GET_ITEM(grid_fast, i);
    PyObject* quad = PySequence_Fast(item, "Each grid update must be (k_idx, gx, gy, gz)");
    if (!quad) {
      Py_DECREF(grid_fast);
      return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(quad) != 4) {
      Py_DECREF(quad);
      Py_DECREF(grid_fast);
      PyErr_SetString(PyExc_ValueError, "Each grid update must have 4 elements");
      return nullptr;
    }
    long k_idx = PyLong_AsLong(PySequence_Fast_GET_ITEM(quad, 0));
    unsigned long gx = PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(quad, 1));
    unsigned long gy = PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(quad, 2));
    unsigned long gz = PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(quad, 3));
    Py_DECREF(quad);
    if (PyErr_Occurred()) {
      Py_DECREF(grid_fast);
      return nullptr;
    }
    if (k_idx < 0 || static_cast<size_t>(k_idx) >= n_kernels) {
      Py_DECREF(grid_fast);
      PyErr_Format(PyExc_IndexError, "kernel index %ld out of range", k_idx);
      return nullptr;
    }
    CubinKernelObject* k = (*self->kernels)[static_cast<size_t>(k_idx)];
    k->gx = static_cast<unsigned int>(gx);
    k->gy = static_cast<unsigned int>(gy);
    k->gz = static_cast<unsigned int>(gz);
  }
  Py_DECREF(grid_fast);

  PyObject* upd_fast = PySequence_Fast(args[1], "slot_updates must be a sequence");
  if (!upd_fast) return nullptr;
  const Py_ssize_t m = PySequence_Fast_GET_SIZE(upd_fast);
  for (Py_ssize_t i = 0; i < m; ++i) {
    PyObject* item = PySequence_Fast_GET_ITEM(upd_fast, i);
    PyObject* triple = PySequence_Fast(item, "Each slot update must be (k_idx, slot_idx, val)");
    if (!triple) {
      Py_DECREF(upd_fast);
      return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(triple) != 3) {
      Py_DECREF(triple);
      Py_DECREF(upd_fast);
      PyErr_SetString(PyExc_ValueError, "Each slot update must have 3 elements");
      return nullptr;
    }
    long k_idx = PyLong_AsLong(PySequence_Fast_GET_ITEM(triple, 0));
    long slot_idx = PyLong_AsLong(PySequence_Fast_GET_ITEM(triple, 1));
    uint64_t val = 0;
    bool ok_val = py_to_u64_bits(PySequence_Fast_GET_ITEM(triple, 2), &val);
    Py_DECREF(triple);
    if (!ok_val || PyErr_Occurred()) {
      Py_DECREF(upd_fast);
      return nullptr;
    }
    if (k_idx < 0 || static_cast<size_t>(k_idx) >= n_kernels) {
      Py_DECREF(upd_fast);
      PyErr_Format(PyExc_IndexError, "kernel index %ld out of range", k_idx);
      return nullptr;
    }
    CubinKernelObject* k = (*self->kernels)[static_cast<size_t>(k_idx)];
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= k->arg_slots->size()) {
      Py_DECREF(upd_fast);
      PyErr_Format(PyExc_IndexError, "slot index %ld out of range for kernel %ld", slot_idx, k_idx);
      return nullptr;
    }
    (*k->arg_slots)[static_cast<size_t>(slot_idx)] = val;
  }
  Py_DECREF(upd_fast);

  unsigned long long stream_val = PyLong_AsUnsignedLongLong(args[2]);
  if (stream_val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    return nullptr;
  }
  CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_val));
  for (CubinKernelObject* k : *self->kernels) {
    CUresult res = launch_kernel_raw(k, stream);
    if (res != CUDA_SUCCESS) {
      g_cuda.set_cuda_error("cuLaunchKernel(sequence_grid_updates)", res);
      return nullptr;
    }
  }
  Py_RETURN_NONE;
}

static PyMethodDef CubinSequence_methods[] = {
    {"launch_all", reinterpret_cast<PyCFunction>(CubinSequence_launch_all), METH_O,
     "Launch all bound kernels sequentially on the given CUstream pointer."},
    {"launch_all_with_last_out",
     reinterpret_cast<PyCFunction>(CubinSequence_launch_all_with_last_out), METH_FASTCALL,
     "Launch all bound kernels and update the last kernel's output pointer in one C++ call."},
    {"launch_all_with_updates",
     reinterpret_cast<PyCFunction>(CubinSequence_launch_all_with_updates), METH_FASTCALL,
     "Apply (kernel_idx, slot_idx, u64_val) in-place updates and launch all kernels in one C++ call."},
    {"launch_all_with_grid_updates",
     reinterpret_cast<PyCFunction>(CubinSequence_launch_all_with_grid_updates), METH_FASTCALL,
     "Apply (k_idx, gx, gy, gz) + (k_idx, slot_idx, u64_val) updates and launch all kernels in one C++ call."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject CubinSequenceType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_cpp_cubin_launcher.CubinSequence",
    sizeof(CubinSequenceObject),
    0,
    reinterpret_cast<destructor>(CubinSequence_dealloc),
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT,
    "Zero-Python-overhead sequence of pre-bound CUDA Driver API CUBIN kernels (v2).",
    0, 0, 0, 0, 0, 0,
    CubinSequence_methods,
    0, 0, 0, 0, 0, 0, 0,
    reinterpret_cast<initproc>(CubinSequence_init),
    0,
    PyType_GenericNew,
};

static PyModuleDef cpp_cubin_module = {
    PyModuleDef_HEAD_INIT,
    "_cpp_cubin_launcher",
    "Lightweight CUDA Driver API CUBIN launcher v2 with in-place multi-ptr updates.",
    -1,
    nullptr,
};

PyMODINIT_FUNC PyInit__cpp_cubin_launcher(void) {
  if (!g_str_data_ptr) {
    g_str_data_ptr = PyUnicode_InternFromString("data_ptr");
    if (!g_str_data_ptr) return nullptr;
  }
  if (!g_str_dtype) {
    g_str_dtype = PyUnicode_InternFromString("dtype");
    if (!g_str_dtype) return nullptr;
  }
  if (PyType_Ready(&CubinKernelType) < 0) return nullptr;
  if (PyType_Ready(&CubinSequenceType) < 0) return nullptr;
  PyObject* m = PyModule_Create(&cpp_cubin_module);
  if (!m) return nullptr;
  Py_INCREF(&CubinKernelType);
  if (PyModule_AddObject(m, "CubinKernel", reinterpret_cast<PyObject*>(&CubinKernelType)) < 0) {
    Py_DECREF(&CubinKernelType);
    Py_DECREF(m);
    return nullptr;
  }
  Py_INCREF(&CubinSequenceType);
  if (PyModule_AddObject(m, "CubinSequence", reinterpret_cast<PyObject*>(&CubinSequenceType)) < 0) {
    Py_DECREF(&CubinSequenceType);
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}
