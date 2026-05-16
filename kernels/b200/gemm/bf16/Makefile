.PHONY: bench profile clean run ptx sass

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(shell git -C $(PWD) rev-parse --show-toplevel):/root -w /root/kernels/b200/gemm/bf16 $(DOCKER_IMAGE)
    ROOT := /root
else
    CMD_PREFIX :=
    ifdef MODAL_ENVIRONMENT
        ROOT := /root
    else
        ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
    endif
endif

SRC := kernel.cu
OUT := out/kernel.out
CMD := ./out/kernel.out

NVCC := nvcc
NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += -lcuda
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += -I$(ROOT)/benchmark/profile

bench:
	APP=b200-gemm-bf16 modal run ../../../../benchmark/modal/main.py --mode benchmark

profile:
	APP=b200-gemm-bf16 modal run ../../../../benchmark/modal/main.py --mode profile

bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

run: bin
	$(CMD)

ptx: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

sass: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin && cuobjdump --dump-sass $(OUT).cubin > $(OUT).sass"

clean:
	rm -rf out/*