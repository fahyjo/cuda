.PHONY: bench run ncu ptx sass clean

SRC ?= NOT_SET
OUT ?= NOT_SET
CMD ?= NOT_SET
CMD_PREFIX ?= NOT_SET
ROOT ?= NOT_SET

NVCC := nvcc
NVCCFLAGS += --std=c++20 -O3 --use_fast_math
NVCCFLAGS += -lcuda
NVCCFLAGS += --expt-extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -Xnvlink=--verbose -Xptxas=--verbose -Xptxas=--warn-on-spills
NVCCFLAGS += -gencode arch=compute_100a,code=sm_100a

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
	$(CMD_PREFIX) $(NVCC) $(SRC) $(NVCCFLAGS) --ptx -o $(OUT).ptx

sass: $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CMD_PREFIX) bash -c "$(NVCC) $(SRC) $(NVCCFLAGS) -cubin -o $(OUT).cubin && cuobjdump --dump-sass $(OUT).cubin > $(OUT).sass"

clean:
	rm -rf out/
