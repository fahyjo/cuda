.PHONY: bench run ncu ptx sass clean


UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(shell git -C $(PWD) rev-parse --show-toplevel):/code -w /code/kernels/b200/attention/mha/forward/bf16/ $(DOCKER_IMAGE)
    ROOT := /code
else
    CMD_PREFIX :=
    ifdef MODAL_ENVIRONMENT
        ROOT := /code
    else
        ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
    endif
endif


SRC := kernel.cu
OUT := out/out
CMD := ./out/out

NVCC := nvcc
NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += -lcuda -lnvidia-ml
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a

NVCCFLAGS += -I$(ROOT)/benchmark

KERNEL_RE ?= ^_Z[0-9]+kernel
AWKDIR := $(ROOT)/benchmark/tools

bench:
	modal run main.py --mode benchmark

bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

run: bin
	$(CMD)

ncu: bin
	ncu --replay-mode kernel --set full -f -k "regex:^kernel$$" --export ./$(OUT).ncu-rep $(CMD)

ptx: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx && awk -v pat='$(KERNEL_RE)' -f $(AWKDIR)/filter_ptx.awk $(OUT).ptx > $(OUT).ptx.tmp && mv $(OUT).ptx.tmp $(OUT).ptx"

sass: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin && cuobjdump --dump-sass $(OUT).cubin | awk -v pat='$(KERNEL_RE)' -f $(AWKDIR)/filter_sass.awk > $(OUT).sass"

clean:
	rm -rf out/
