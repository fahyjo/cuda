.PHONY: modal clean bin ptx sass

SRC := kernel.cu
OUT := out/out

NVCC := nvcc
NVCCFLAGS += -O3 --use_fast_math
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += --expt-relaxed-constexpr --std=c++20
NVCCFLAGS += -lcuda
NVCCFLAGS += -Xptxas=--warn-on-spills -Xptxas=--verbose -Xnvlink=--verbose

modal:
	modal run modal/run_modal.py

bin: $(SRC)
	$(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

ptx: $(SRC)
	$(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

sass: bin
	cuobjdump --dump-sass $(OUT) > $(OUT).sass

clean:
	rm -f $(OUT).ptx $(OUT).sass