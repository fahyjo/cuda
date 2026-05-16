.PHONY: bench bin run

SRC := kernel.cu
OUT := out/kernel.out
CMD := ./out/kernel.out

NVCC := nvcc
NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += -lcuda -lcublas
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a

bench:
	APP=cublas-b200-gemm-bf16 modal run ../modal/main.py --mode benchmark

bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

run: bin
	$(CMD)