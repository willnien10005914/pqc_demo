// ML-KEM-768 on the Jetson Orin GPU through NVIDIA cuPQC.
//   cupqc_mlkem bench <batch>    batched keygen/encaps/decaps timing, JSON on stdout
//   cupqc_mlkem encaps <pk_hex>  one encapsulation, JSON {ct, ss} on stdout
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <pk.hpp>
using namespace cupqc;

using Key = decltype(ML_KEM_768() + Function<function::Keygen>() + Block() + BlockDim<128>());
using Enc = decltype(ML_KEM_768() + Function<function::Encaps>() + Block() + BlockDim<128>());
using Dec = decltype(ML_KEM_768() + Function<function::Decaps>() + Block() + BlockDim<128>());

__global__ void keygen_k(uint8_t* pk, uint8_t* sk, uint8_t* ws, uint8_t* rnd) {
    __shared__ uint8_t smem[Key::shared_memory_size];
    int b = blockIdx.x;
    Key().execute(pk + b * Key::public_key_size, sk + b * Key::secret_key_size,
                  rnd + b * Key::entropy_size, ws + b * Key::workspace_size, smem);
}
__global__ void encaps_k(uint8_t* ct, uint8_t* ss, const uint8_t* pk, uint8_t* ws, uint8_t* rnd) {
    __shared__ uint8_t smem[Enc::shared_memory_size];
    int b = blockIdx.x;
    Enc().execute(ct + b * Enc::ciphertext_size, ss + b * Enc::shared_secret_size,
                  pk + b * Enc::public_key_size, rnd + b * Enc::entropy_size,
                  ws + b * Enc::workspace_size, smem);
}
__global__ void decaps_k(uint8_t* ss, const uint8_t* ct, const uint8_t* sk, uint8_t* ws) {
    __shared__ uint8_t smem[Dec::shared_memory_size];
    int b = blockIdx.x;
    Dec().execute(ss + b * Dec::shared_secret_size, ct + b * Dec::ciphertext_size,
                  sk + b * Dec::secret_key_size, ws + b * Dec::workspace_size, smem);
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; i++) { s[2 * i] = d[p[i] >> 4]; s[2 * i + 1] = d[p[i] & 15]; }
    return s;
}

static bool unhex(const char* s, std::vector<uint8_t>& out) {
    size_t n = strlen(s);
    if (n % 2) return false;
    out.resize(n / 2);
    for (size_t i = 0; i < n / 2; i++) {
        unsigned v;
        if (sscanf(s + 2 * i, "%2x", &v) != 1) return false;
        out[i] = (uint8_t)v;
    }
    return true;
}

static int bench(unsigned batch) {
    uint8_t *pk, *sk, *ct, *ss1, *ss2;
    cudaMalloc(&pk, Key::public_key_size * batch);
    cudaMalloc(&sk, Key::secret_key_size * batch);
    cudaMalloc(&ct, Enc::ciphertext_size * batch);
    cudaMalloc(&ss1, Enc::shared_secret_size * batch);
    cudaMalloc(&ss2, Dec::shared_secret_size * batch);
    auto wsk = make_workspace<Key>(batch);
    auto wse = make_workspace<Enc>(batch);
    auto wsd = make_workspace<Dec>(batch);
    auto rk = get_entropy<Key>(batch);
    auto re = get_entropy<Enc>(batch);

    // warm-up so JIT/module loading is not counted
    keygen_k<<<1, Key::BlockDim>>>(pk, sk, wsk, rk);
    cudaDeviceSynchronize();

    auto t = std::chrono::steady_clock::now();
    keygen_k<<<batch, Key::BlockDim>>>(pk, sk, wsk, rk);
    cudaDeviceSynchronize();
    double tk = ms_since(t);

    t = std::chrono::steady_clock::now();
    encaps_k<<<batch, Enc::BlockDim>>>(ct, ss1, pk, wse, re);
    cudaDeviceSynchronize();
    double te = ms_since(t);

    t = std::chrono::steady_clock::now();
    decaps_k<<<batch, Dec::BlockDim>>>(ss2, ct, sk, wsd);
    cudaDeviceSynchronize();
    double td = ms_since(t);

    std::vector<uint8_t> h1(Enc::shared_secret_size * batch), h2(h1.size());
    cudaMemcpy(h1.data(), ss1, h1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(h2.data(), ss2, h2.size(), cudaMemcpyDeviceToHost);
    unsigned ok = 0;
    for (unsigned i = 0; i < batch; i++)
        ok += memcmp(&h1[i * 32], &h2[i * 32], 32) == 0;

    cudaError_t err = cudaGetLastError();
    printf("{\"engine\":\"cuPQC ML-KEM-768 (GPU)\",\"batch\":%u,\"keygen_ms\":%.3f,\"encaps_ms\":%.3f,"
           "\"decaps_ms\":%.3f,\"match\":%u,\"cuda\":\"%s\"}\n",
           batch, tk, te, td, ok, cudaGetErrorString(err));

    cudaFree(pk); cudaFree(sk); cudaFree(ct); cudaFree(ss1); cudaFree(ss2);
    destroy_workspace(wsk); destroy_workspace(wse); destroy_workspace(wsd);
    release_entropy(rk); release_entropy(re);
    return (err == cudaSuccess && ok == batch) ? 0 : 1;
}

static int encaps_one(const char* pk_hex) {
    std::vector<uint8_t> hpk;
    if (!unhex(pk_hex, hpk) || hpk.size() != Enc::public_key_size) {
        printf("{\"error\":\"public key must be %u bytes\"}\n", (unsigned)Enc::public_key_size);
        return 2;
    }
    uint8_t *pk, *ct, *ss;
    cudaMalloc(&pk, Enc::public_key_size);
    cudaMalloc(&ct, Enc::ciphertext_size);
    cudaMalloc(&ss, Enc::shared_secret_size);
    cudaMemcpy(pk, hpk.data(), hpk.size(), cudaMemcpyHostToDevice);
    auto ws = make_workspace<Enc>(1);
    auto rnd = get_entropy<Enc>(1);

    auto t = std::chrono::steady_clock::now();
    encaps_k<<<1, Enc::BlockDim>>>(ct, ss, pk, ws, rnd);
    cudaDeviceSynchronize();
    double te = ms_since(t);

    std::vector<uint8_t> hct(Enc::ciphertext_size), hss(Enc::shared_secret_size);
    cudaMemcpy(hct.data(), ct, hct.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hss.data(), ss, hss.size(), cudaMemcpyDeviceToHost);
    cudaError_t err = cudaGetLastError();
    printf("{\"ct\":\"%s\",\"ss\":\"%s\",\"encaps_ms\":%.3f,\"cuda\":\"%s\"}\n",
           hex(hct.data(), hct.size()).c_str(), hex(hss.data(), hss.size()).c_str(), te,
           cudaGetErrorString(err));
    cudaFree(pk); cudaFree(ct); cudaFree(ss);
    destroy_workspace(ws); release_entropy(rnd);
    return err == cudaSuccess ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 3 && !strcmp(argv[1], "bench")) return bench((unsigned)atoi(argv[2]));
    if (argc >= 3 && !strcmp(argv[1], "encaps")) return encaps_one(argv[2]);
    fprintf(stderr, "usage: %s bench <batch> | encaps <pk_hex>\n", argv[0]);
    return 2;
}
