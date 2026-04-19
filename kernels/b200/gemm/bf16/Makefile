.PHONY: modal clean bin ptx sass docker-bin docker-ptx docker-sass

SRC := kernel.cu
OUT := out/out

NVCC := nvcc
NVCCFLAGS += -O3 --use_fast_math
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += --expt-relaxed-constexpr --std=c++20
NVCCFLAGS += -lcuda
NVCCFLAGS += -Xptxas=--warn-on-spills -Xptxas=--verbose -Xnvlink=--verbose

DOCKER_IMAGE := nvidia/cuda:13.2.0-devel-ubuntu24.04
DOCKER_RUN := docker run --rm --platform linux/amd64 -v $(PWD):/workspace -w /workspace $(DOCKER_IMAGE)

modal:
	modal run modal/run_modal.py

bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

ptx: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

sass: bin
	$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin
	cuobjdump --dump-sass $(OUT).cubin > $(OUT).sass

docker-bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(DOCKER_RUN) $(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

docker-ptx: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(DOCKER_RUN) $(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

docker-sass: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(DOCKER_RUN) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin && cuobjdump --dump-sass $(OUT).cubin > $(OUT).sass"

clean:
	rm -rf out/*