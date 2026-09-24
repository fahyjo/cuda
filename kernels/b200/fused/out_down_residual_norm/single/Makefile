UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(shell git -C $(PWD) rev-parse --show-toplevel):/code -w /code/kernels/b200/fused/out_down_residual_norm/single/ $(DOCKER_IMAGE)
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
APP_NAME := b200-out-down-residual-norm-single

NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += -I$(ROOT)/benchmark
LDFLAGS += -lcuda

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

KERNEL_RE ?= ^_Z[0-9]+kernel
AWKDIR := $(ROOT)/benchmark/tools
KERNEL_PTX := $(dir $(OUT))kernel.ptx
KERNEL_SASS := $(dir $(OUT))kernel.sass

bench:
	APP_NAME=$(APP_NAME) modal run ../main.py --mode benchmark
	
test:
	APP_NAME=$(APP_NAME) modal run ../main.py --mode test

bin:
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) $(LDFLAGS) -o $(OUT)

run: bin
	$(CMD)

ncu: bin
	ncu --replay-mode kernel --set full -f -k "regex:^kernel$$" --export ./$(OUT).ncu-rep $(CMD)

ptx: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx && awk -v pat='$(KERNEL_RE)' -f $(AWKDIR)/filter_ptx.awk $(OUT).ptx > $(KERNEL_PTX)"

sass: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin && cuobjdump --dump-sass $(OUT).cubin > $(OUT).sass && awk -v pat='$(KERNEL_RE)' -f $(AWKDIR)/filter_sass.awk $(OUT).sass > $(KERNEL_SASS)"

clean:
	rm -rf out/

.PHONY: bench test bin run ncu ptx sass clean
