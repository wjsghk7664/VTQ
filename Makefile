NVCC      ?= nvcc
CXX       ?= g++
CUDA_ARCH ?= sm_70
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(CUDA_ARCH)
CXXFLAGS  ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

.PHONY: all cuda host-test py-test test clean

all: libvtq_enc.so vtq_enc_test vtq_host_test

libvtq_enc.so: src/vtq_encoder_sm70.cu include/vtq/vtq.h
	$(NVCC) $(NVCCFLAGS) --shared -Xcompiler -fPIC -Iinclude src/vtq_encoder_sm70.cu -o $@

vtq_enc_test: src/vtq_encoder_sm70.cu include/vtq/vtq.h
	$(NVCC) $(NVCCFLAGS) -DVTQ_ENC_MAIN=1 -Iinclude src/vtq_encoder_sm70.cu -o $@

vtq_host_test: tests/vtq_host_test.cpp include/vtq/vtq.h
	$(CXX) $(CXXFLAGS) -Iinclude tests/vtq_host_test.cpp -o $@

host-test: vtq_host_test
	./vtq_host_test

py-test:
	python3 python/vtq_codec.py --self-test
	python3 tests/test_vtq_1_1.py

test: host-test py-test
	@if [ -x ./vtq_enc_test ]; then ./vtq_enc_test; fi

clean:
	rm -f libvtq_enc.so vtq_enc_test vtq_host_test
