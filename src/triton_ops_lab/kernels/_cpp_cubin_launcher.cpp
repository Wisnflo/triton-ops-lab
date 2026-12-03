#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

// Minimal CUDA Driver API ABI definitions (avoids build-time <cuda.h> dependency).
typedef int CUresult;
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

struct CudaDriverApi {
  void* handle = nullptr;
  fn_cuModuleLoadData cuModuleLoadData = nullptr;
  fn_cuModuleUnload cuModuleUnload = nullptr;
  fn_cuModuleGetFunction cuModuleGetFunction = nullptr;
  fn_cuFuncSetAttribute cuFuncSetAttribute = nullptr;
  fn_cuLaunchKernel cuLaunchKernel = nullptr;
  fn_cuGetErrorString cuGetErrorString = nullptr;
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

typedef struct {
  PyObject_HEAD
  CUmodule mod;
  CUfunction func;
  unsigned int gx, gy, gz;
  unsigned int bx, by, bz;
  unsigned int shared_bytes;
  int out_slot;
  std::vector<uint64_t>* arg_slots;
  std::vector<void*>* arg_ptrs;
} CubinKernelObject;

static void CubinKernel_dealloc(CubinKernelObject* self) {
  if (self->mod && g_cuda.loaded && g_cuda.cuModuleUnload) {
    g_cuda.cuModuleUnload(self->mod);
    self->mod = nullptr;
  }
  delete self->arg_slots;
  delete self->arg_ptrs;
  self->arg_slots = nullptr;
  self->arg_ptrs = nullptr;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int CubinKernel_init(CubinKernelObject* self, PyObject* args, PyObject* kwds) {
  static const char* kwlist[] = {
      "cubin", "func_name", "gx", "gy", "gz", "bx", "shared_bytes", "arg_slots_bytes", "out_slot",
      nullptr};
  Py_buffer cubin_buf;
  const char* func_name = nullptr;
  unsigned int gx = 1, gy = 1, gz = 1, bx = 128, shared_bytes = 0;
  Py_buffer slots_buf;
  int out_slot = -1;

  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "y*sIIIIIy*i", const_cast<char**>(kwlist),
          &cubin_buf, &func_name, &gx, &gy, &gz, &bx, &shared_bytes, &slots_buf, &out_slot)) {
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

  CUmodule mod = nullptr;
  CUresult res = g_cuda.cuModuleLoadData(&mod, cubin_buf.buf);
  PyBuffer_Release(&cubin_buf);
  if (res != CUDA_SUCCESS) {
    PyBuffer_Release(&slots_buf);
    g_cuda.set_cuda_error("cuModuleLoadData", res);
    return -1;
  }

  CUfunction func = nullptr;
  res = g_cuda.cuModuleGetFunction(&func, mod, func_name);
  if (res != CUDA_SUCCESS) {
    g_cuda.cuModuleUnload(mod);
    PyBuffer_Release(&slots_buf);
    g_cuda.set_cuda_error("cuModuleGetFunction", res);
    return -1;
  }

  if (shared_bytes > 49152) {
    res = g_cuda.cuFuncSetAttribute(
        func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(shared_bytes));
    if (res != CUDA_SUCCESS) {
      g_cuda.cuModuleUnload(mod);
      PyBuffer_Release(&slots_buf);
      g_cuda.set_cuda_error("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)", res);
      return -1;
    }
  }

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

  self->arg_slots = new std::vector<uint64_t>(n_slots);
  if (n_slots > 0) {
    std::memcpy(self->arg_slots->data(), slots_buf.buf, static_cast<size_t>(slots_buf.len));
  }
  PyBuffer_Release(&slots_buf);

  self->arg_ptrs = new std::vector<void*>(n_slots);
  for (size_t i = 0; i < n_slots; ++i) {
    (*self->arg_ptrs)[i] = &((*self->arg_slots)[i]);
  }
  return 0;
}

static inline CUresult launch_kernel_raw(CubinKernelObject* k, CUstream stream) {
  return g_cuda.cuLaunchKernel(
      k->func,
      k->gx, k->gy, k->gz,
      k->bx, k->by, k->bz,
      k->shared_bytes,
      stream,
      k->arg_ptrs->empty() ? nullptr : k->arg_ptrs->data(),
      nullptr);
}

static bool apply_slot_updates(CubinKernelObject* k, PyObject* slot_indices, PyObject* values) {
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
    unsigned long long val = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(val_fast, i));
    if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
      Py_DECREF(idx_fast);
      Py_DECREF(val_fast);
      return false;
    }
    (*k->arg_slots)[static_cast<size_t>(slot)] = static_cast<uint64_t>(val);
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
    unsigned long long val = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(triple, 2));
    Py_DECREF(triple);
    if (PyErr_Occurred()) {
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
    (*k->arg_slots)[static_cast<size_t>(slot_idx)] = static_cast<uint64_t>(val);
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

static PyMethodDef CubinSequence_methods[] = {
    {"launch_all", reinterpret_cast<PyCFunction>(CubinSequence_launch_all), METH_O,
     "Launch all bound kernels sequentially on the given CUstream pointer."},
    {"launch_all_with_last_out",
     reinterpret_cast<PyCFunction>(CubinSequence_launch_all_with_last_out), METH_FASTCALL,
     "Launch all bound kernels and update the last kernel's output pointer in one C++ call."},
    {"launch_all_with_updates",
     reinterpret_cast<PyCFunction>(CubinSequence_launch_all_with_updates), METH_FASTCALL,
     "Apply (kernel_idx, slot_idx, u64_val) in-place updates and launch all kernels in one C++ call."},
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
