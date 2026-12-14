CUPQC_SDK_DIR ?= $(HOME)/cupqc/cupqc-sdk-0.6.1-aarch64
NVCC ?= /usr/local/cuda/bin/nvcc

cupqc_mlkem: cupqc_mlkem.cu
	$(NVCC) -dlto -arch=sm_87 -std=c++17 --expt-relaxed-constexpr -O3 \
	  -I$(CUPQC_SDK_DIR)/include -I$(CUPQC_SDK_DIR)/include/cupqc \
	  -L$(CUPQC_SDK_DIR)/lib -lcupqc-pk -o $@ $<

clean:
	rm -f cupqc_mlkem
