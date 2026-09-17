UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(shell git -C $(PWD) rev-parse --show-toplevel):/code -w /code/kernels/b200/attention/mha/forward/bf16/baselines/cudnn $(DOCKER_IMAGE)
    ROOT := /code
else
    CMD_PREFIX :=
    ifdef MODAL_TASK_ID
        ROOT := /code
    else
        ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
    endif
endif

SRC := kernel.cu

NVCC := nvcc
PYTHON := python3

NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += -I$(ROOT)/benchmark

CUDNN_DIR = $(shell $(PYTHON) -c "import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])")
CUDNN_FE_INCLUDES = $(shell $(PYTHON) -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['purelib'], 'include'))")
NVCCFLAGS += -I$(CUDNN_DIR)/include -I$(CUDNN_FE_INCLUDES)

LDFLAGS += -lcuda
LDFLAGS += -L$(CUDNN_DIR)/lib -Xlinker -rpath -Xlinker $(CUDNN_DIR)/lib -l:libcudnn.so.9
LDFLAGS += -lnvrtc

ifeq ($(MODE),TEST)
PYTHON_INCLUDES := $(shell $(PYTHON) -c "import sysconfig; print('-I' + sysconfig.get_path('include'))")
PYTORCH_INCLUDES := $(shell $(PYTHON) -c "from torch.utils.cpp_extension import include_paths; print(' '.join('-I' + p for p in include_paths()))")
PYTORCH_LIBDIR := $(shell $(PYTHON) -c "from torch.utils.cpp_extension import library_paths; print(' '.join('-L' + p for p in library_paths()))")
EXT_NAME := _C
EXT_SUFFIX := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
OUT := $(EXT_NAME)$(EXT_SUFFIX)
CMD := $(PYTHON) test.py
NVCCFLAGS += -Xcompiler=-fPIC
NVCCFLAGS += -diag-suppress 3189
NVCCFLAGS += -DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=$(EXT_NAME)
NVCCFLAGS += $(PYTHON_INCLUDES) $(PYTORCH_INCLUDES)
NVCCFLAGS += -DTEST_COMPILE
LDFLAGS += $(PYTORCH_LIBDIR)
LDFLAGS += -shared -ltorch_python -ltorch_cuda -ltorch_cpu -ltorch -lc10_cuda -lc10
else
OUT := out/out
CMD := ./$(OUT)
LDFLAGS += -lnvidia-ml
endif

bench:
	modal run main.py --mode benchmark
	
test:
	modal run main.py --mode test

bin:
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) $(LDFLAGS) -o $(OUT)

run: bin
	$(CMD)

clean:
	rm -rf out/

.PHONY: bench test bin run clean
