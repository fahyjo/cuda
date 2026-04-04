SRC := kernel.cu
OUT := kernel.out

NVCC := nvcc
NVCCFLAGS += -O3 --use_fast_math
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a
NVCCFLAGS += --expt-relaxed-constexpr --std=c++20
NVCCFLAGS += -lcuda

ptx: $(SRC)
	$(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

clean:
	rm -f $(OUT).ptx