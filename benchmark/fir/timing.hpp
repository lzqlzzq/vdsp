#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <string_view>

inline double measure(std::string_view name, int taps, auto fn) {
    using Clock = std::chrono::steady_clock;
    fn();
    std::array<double, 9> samples;
    for (double &us : samples) {
        auto start = Clock::now();
        fn();
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    std::cout << name << ',' << taps << ',' << samples[4] << '\n';
    return samples[4];
}
