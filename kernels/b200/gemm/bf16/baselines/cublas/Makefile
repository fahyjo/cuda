.PHONY: bench bin run

SRC := kernel.cu
OUT := out/out
CMD := ./out/out

ifdef MODAL_ENVIRONMENT
    ROOT := /code
else
    ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
endif

NVCC := nvcc
NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += -lcuda -lcublas -lnvidia-ml
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a

NVCCFLAGS += -I$(ROOT)/benchmark

bench:
	modal run main.py --mode benchmark

bin: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(NVCC) $(SRC) $(NVCCFLAGS) -o $(OUT)

run: bin
	$(CMD)