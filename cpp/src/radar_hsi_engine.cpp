#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#ifdef RADAR_HSI_USE_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace radar_hsi {

// Fast O(H*W) 2D Integral-Image Annular-Ring CA-CFAR detector.
// Computes exact local mean & std in the ring [guard_px, bg_px] around each pixel.
struct CfarResult {
    std::vector<float> z_score;
    std::vector<uint8_t> triggers;
    double elapsed_ms = 0.0;
};

CfarResult run_integral_cfar(
    const float* img,
    const uint8_t* valid,
    int H,
    int W,
    int guard_px,
    int bg_px,
    float pfa_sigma
) {
    auto t0 = std::chrono::high_resolution_clock::now();
    const int stride = W + 1;
    std::vector<double> sat_cnt((H + 1) * stride, 0.0);
    std::vector<double> sat_sum((H + 1) * stride, 0.0);
    std::vector<double> sat_sq((H + 1) * stride, 0.0);

    for (int r = 0; r < H; ++r) {
        double row_c = 0.0, row_s = 0.0, row_q = 0.0;
        const int prev_row = r * stride;
        const int curr_row = (r + 1) * stride;
        const int img_row = r * W;
        for (int c = 0; c < W; ++c) {
            const uint8_t v = valid[img_row + c];
            const double val = v ? static_cast<double>(img[img_row + c]) : 0.0;
            row_c += v ? 1.0 : 0.0;
            row_s += val;
            row_q += val * val;
            sat_cnt[curr_row + c + 1] = sat_cnt[prev_row + c + 1] + row_c;
            sat_sum[curr_row + c + 1] = sat_sum[prev_row + c + 1] + row_s;
            sat_sq[curr_row + c + 1] = sat_sq[prev_row + c + 1] + row_q;
        }
    }

    auto rect_sum = [&](const std::vector<double>& sat, int r0, int c0, int r1, int c1) -> double {
        r0 = std::max(0, r0);
        c0 = std::max(0, c0);
        r1 = std::min(H, r1);
        c1 = std::min(W, c1);
        if (r1 <= r0 || c1 <= c0) return 0.0;
        return sat[r1 * stride + c1] - sat[r0 * stride + c1] - sat[r1 * stride + c0] + sat[r0 * stride + c0];
    };

    CfarResult res;
    res.z_score.assign(static_cast<size_t>(H) * W, 0.0f);
    res.triggers.assign(static_cast<size_t>(H) * W, 0);

    for (int r = 0; r < H; ++r) {
        const int or0 = r - bg_px, or1 = r + bg_px + 1;
        const int ir0 = r - guard_px, ir1 = r + guard_px + 1;
        for (int c = 0; c < W; ++c) {
            const size_t idx = static_cast<size_t>(r) * W + c;
            if (!valid[idx]) continue;
            const int oc0 = c - bg_px, oc1 = c + bg_px + 1;
            const int ic0 = c - guard_px, ic1 = c + guard_px + 1;

            const double n_out = rect_sum(sat_cnt, or0, oc0, or1, oc1);
            const double n_in = rect_sum(sat_cnt, ir0, ic0, ir1, ic1);
            const double cnt = std::max(n_out - n_in, 1.0);

            const double s_out = rect_sum(sat_sum, or0, oc0, or1, oc1);
            const double s_in = rect_sum(sat_sum, ir0, ic0, ir1, ic1);
            const double q_out = rect_sum(sat_sq, or0, oc0, or1, oc1);
            const double q_in = rect_sum(sat_sq, ir0, ic0, ir1, ic1);

            const double mean = (s_out - s_in) / cnt;
            const double var = std::max((q_out - q_in) / cnt - mean * mean, 1e-4);
            const double z = (static_cast<double>(img[idx]) - mean) / std::sqrt(var);
            res.z_score[idx] = static_cast<float>(z);
            if (z > static_cast<double>(pfa_sigma)) {
                res.triggers[idx] = 1;
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// Exact O(N^2 * M) Hungarian (Kuhn-Munkres / Jonker-Volgenant potential) solver
// for rectangular cost matrix C of shape (N x M). Supports N <= M or N > M via transpose.
struct HungarianResult {
    std::vector<int32_t> row_to_col;
    double total_cost = 0.0;
    double elapsed_ms = 0.0;
};

HungarianResult solve_hungarian(const double* cost_mat, int N, int M) {
    auto t0 = std::chrono::high_resolution_clock::now();
    HungarianResult res;
    res.row_to_col.assign(N, -1);
    if (N == 0 || M == 0) return res;

    bool transposed = (N > M);
    int rows = transposed ? M : N;
    int cols = transposed ? N : M;

    auto cost_at = [&](int r, int c) -> double {
        return transposed ? cost_mat[c * M + r] : cost_mat[r * M + c];
    };

    const double INF = 1e18;
    std::vector<double> u(rows + 1, 0.0), v(cols + 1, 0.0);
    std::vector<int> p(cols + 1, 0), way(cols + 1, 0);

    for (int i = 1; i <= rows; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(cols + 1, INF);
        std::vector<uint8_t> used(cols + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = INF;
            int j1 = 0;
            for (int j = 1; j <= cols; ++j) {
                if (!used[j]) {
                    double cur = cost_at(i0 - 1, j - 1) - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= cols; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> match_row(rows, -1);
    for (int j = 1; j <= cols; ++j) {
        if (p[j] > 0) match_row[p[j] - 1] = j - 1;
    }

    double total = 0.0;
    if (!transposed) {
        for (int i = 0; i < N; ++i) {
            res.row_to_col[i] = match_row[i];
            if (match_row[i] >= 0) total += cost_mat[i * M + match_row[i]];
        }
    } else {
        for (int c = 0; c < M; ++c) {
            int r = match_row[c];
            if (r >= 0) {
                res.row_to_col[r] = c;
                total += cost_mat[r * M + c];
            }
        }
    }
    res.total_cost = total;
    auto t1 = std::chrono::high_resolution_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

int run_self_test() {
    // 1. Test integral-image CFAR on synthetic 64x64 scene with bright hull at (32, 32)
    const int H = 64, W = 64;
    std::vector<float> img(H * W, -20.0f);
    std::vector<uint8_t> valid(H * W, 1);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            img[r * W + c] += 0.25f * static_cast<float>((r * 7 + c * 13) % 5 - 2);
        }
    }
    img[32 * W + 32] = -2.0f;
    auto cfar = run_integral_cfar(img.data(), valid.data(), H, W, 3, 10, 4.5f);
    if (cfar.triggers[32 * W + 32] != 1) {
        std::cerr << "[FAIL] CFAR missed injected vessel hull\n";
        return 1;
    }

    // 2. Test exact Hungarian assignment on known 3x3 cost matrix
    double C[9] = {
        10.0, 1.0, 9.0,
        2.0,  8.0, 7.0,
        6.0,  5.0, 3.0
    };
    auto hres = solve_hungarian(C, 3, 3);
    if (hres.row_to_col[0] != 1 || hres.row_to_col[1] != 0 || hres.row_to_col[2] != 2 ||
        std::fabs(hres.total_cost - 6.0) > 1e-9) {
        std::cerr << "[FAIL] Hungarian mismatch: cost=" << hres.total_cost << "\n";
        return 1;
    }

    std::cout << "{\"self_test\":\"PASS\",\"cfar_ms\":" << std::fixed << std::setprecision(3)
              << cfar.elapsed_ms << ",\"hungarian_ms\":" << hres.elapsed_ms
              << ",\"ort_enabled\":"
#ifdef RADAR_HSI_USE_ORT
              << "true"
#else
              << "false"
#endif
              << "}\n";
    return 0;
}

}  // namespace radar_hsi

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: radar_hsi_engine --self-test | --cfar ... | --hungarian ... | --onnx ...\n";
        return 2;
    }
    std::string mode = argv[1];

    if (mode == "--self-test") {
        return radar_hsi::run_self_test();
    }

    if (mode == "--cfar" && argc >= 9) {
        std::string in_path = argv[2];
        std::string out_path = argv[3];
        int H = std::stoi(argv[4]);
        int W = std::stoi(argv[5]);
        int guard_px = std::stoi(argv[6]);
        int bg_px = std::stoi(argv[7]);
        float pfa_sigma = std::stof(argv[8]);

        const size_t N = static_cast<size_t>(H) * W;
        std::vector<float> img(N);
        std::vector<uint8_t> valid(N);
        std::ifstream fin(in_path, std::ios::binary);
        if (!fin) {
            std::cerr << "Cannot open input: " << in_path << "\n";
            return 1;
        }
        fin.read(reinterpret_cast<char*>(img.data()), N * sizeof(float));
        fin.read(reinterpret_cast<char*>(valid.data()), N * sizeof(uint8_t));

        auto res = radar_hsi::run_integral_cfar(img.data(), valid.data(), H, W, guard_px, bg_px, pfa_sigma);
        std::ofstream fout(out_path, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(res.z_score.data()), N * sizeof(float));
        fout.write(reinterpret_cast<const char*>(res.triggers.data()), N * sizeof(uint8_t));

        size_t n_trig = std::accumulate(res.triggers.begin(), res.triggers.end(), size_t{0});
        std::cout << "{\"mode\":\"cfar\",\"H\":" << H << ",\"W\":" << W
                  << ",\"n_triggers\":" << n_trig
                  << ",\"elapsed_ms\":" << std::fixed << std::setprecision(3) << res.elapsed_ms << "}\n";
        return 0;
    }

    if (mode == "--hungarian" && argc >= 6) {
        std::string in_path = argv[2];
        std::string out_path = argv[3];
        int N = std::stoi(argv[4]);
        int M = std::stoi(argv[5]);
        std::vector<double> cost(static_cast<size_t>(N) * M);
        std::ifstream fin(in_path, std::ios::binary);
        if (!fin) return 1;
        fin.read(reinterpret_cast<char*>(cost.data()), cost.size() * sizeof(double));

        auto res = radar_hsi::solve_hungarian(cost.data(), N, M);
        std::ofstream fout(out_path, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(res.row_to_col.data()), N * sizeof(int32_t));
        fout.write(reinterpret_cast<const char*>(&res.total_cost), sizeof(double));

        std::cout << "{\"mode\":\"hungarian\",\"N\":" << N << ",\"M\":" << M
                  << ",\"total_cost\":" << std::fixed << std::setprecision(6) << res.total_cost
                  << ",\"elapsed_ms\":" << std::setprecision(3) << res.elapsed_ms << "}\n";
        return 0;
    }

    if (mode == "--onnx" && argc >= 9) {
#ifdef RADAR_HSI_USE_ORT
        std::string model_path = argv[2];
        std::string in_path = argv[3];
        std::string out_path = argv[4];
        int64_t B = std::stoll(argv[5]);
        int64_t C = std::stoll(argv[6]);
        int64_t H = std::stoll(argv[7]);
        int64_t W = std::stoll(argv[8]);
        int runs = (argc >= 10) ? std::stoi(argv[9]) : 10;

        size_t n_in = static_cast<size_t>(B * C * H * W);
        std::vector<float> inp(n_in);
        std::ifstream fin(in_path, std::ios::binary);
        if (!fin) return 1;
        fin.read(reinterpret_cast<char*>(inp.data()), n_in * sizeof(float));

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "radar_hsi_cpp");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session session(env, model_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name = session.GetInputNameAllocated(0, alloc);
        auto out_name = session.GetOutputNameAllocated(0, alloc);
        const char* in_names[] = {in_name.get()};
        const char* out_names[] = {out_name.get()};

        std::vector<int64_t> in_shape = {B, C, H, W};
        auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(mem_info, inp.data(), n_in, in_shape.data(), in_shape.size());

        // Warmup
        auto out_tensors = session.Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < runs; ++i) {
            out_tensors = session.Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double mean_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, runs);

        auto out_info = out_tensors[0].GetTensorTypeAndShapeInfo();
        size_t n_out = out_info.GetElementCount();
        const float* out_ptr = out_tensors[0].GetTensorData<float>();
        std::ofstream fout(out_path, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(out_ptr), n_out * sizeof(float));

        std::cout << "{\"mode\":\"onnx\",\"B\":" << B << ",\"n_out\":" << n_out
                  << ",\"mean_ms\":" << std::fixed << std::setprecision(4) << mean_ms
                  << ",\"fps\":" << std::setprecision(1) << (1000.0 * B / std::max(1e-6, mean_ms)) << "}\n";
        return 0;
#else
        std::cerr << "ONNX Runtime support not enabled in this build.\n";
        return 3;
#endif
    }

    std::cerr << "Unknown or incomplete arguments for mode: " << mode << "\n";
    return 2;
}
