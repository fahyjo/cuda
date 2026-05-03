.PHONY: modal clean bin ptx sass

SRC := kernel.cu
OUT := out/out

NVCC := nvcc
NVCCFLAGS += -O3 --use_fast_math
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += --expt-relaxed-constexpr --std=c++20
NVCCFLAGS += -lcuda
NVCCFLAGS += -Xptxas=--warn-on-spills -Xptxas=--verbose -Xnvlink=--verbose

# Detect OS and set command prefix
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    # Mac - use Docker
    DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
    CMD_PREFIX := docker run --rm --platform linux/amd64 -v $(PWD):/workspace -w /workspace $(DOCKER_IMAGE)
else
    # Linux - run directly
    CMD_PREFIX :=
endif

modal:
	modal run modal/run_modal.py

bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

ptx: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

sass: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin && cuobjdump --dump-sass $(OUT).cubin > $(OUT).sass"

clean:
	rm -rf out/*