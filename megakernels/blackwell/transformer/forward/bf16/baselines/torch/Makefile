UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
else
    ifdef MODAL_TASK_ID
        ROOT := /code
    else
        ROOT := $(shell git -C $(PWD) rev-parse --show-toplevel)
    endif
endif

PYTHON := python3
CMD := PYTHONPATH=$(ROOT) $(PYTHON) -u kernel.py

bench:
	modal run main.py --mode benchmark

run:
	$(CMD) eager
	$(CMD) compile

.PHONY: bench run
