// Drives the simulated chip: loads the program and the weights, feeds tokens one at a
// time, writes every logit to a file and counts cycles per instruction.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "Vchip_sim.h"
#include "verilated.h"

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(2);
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct Counters {
    uint64_t cycles = 0, busy = 0, stall_memory = 0, stall_drain = 0;
};

template <typename Port>
void put_bytes(Port& port, const uint8_t* data, size_t count) {
    if constexpr (std::is_integral_v<Port>) {
        port = 0;
        for (size_t i = 0; i < count; ++i) port |= static_cast<Port>(data[i]) << (8 * i);
    } else {
        for (size_t w = 0; w < (count + 3) / 4; ++w) {
            uint32_t word = 0;
            for (size_t i = 0; i < 4 && 4 * w + i < count; ++i)
                word |= static_cast<uint32_t>(data[4 * w + i]) << (8 * i);
            port[w] = word;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    auto context = std::make_unique<VerilatedContext>();
    context->commandArgs(argc, argv);
    std::map<std::string, std::string> options;
    for (int i = 1; i + 1 < argc; i += 2) options[argv[i]] = argv[i + 1];
    auto number = [&](const std::string& key, long fallback) {
        return options.count(key) ? std::stol(options[key]) : fallback;
    };

    auto dut = std::make_unique<Vchip_sim>(context.get());
    const size_t lanes = sizeof(dut->load_data) < LANES ? sizeof(dut->load_data) : LANES;
    uint64_t cycles = 0;
    auto tick = [&] {
        dut->clk = 0;
        dut->eval();
        dut->clk = 1;
        dut->eval();
        ++cycles;
    };

    dut->rst_n = 0;
    dut->start = dut->prog_we = dut->load_we = 0;
    dut->latency = number("--latency", 1);
    dut->gap = number("--gap", 0);
    dut->refresh_interval = number("--refresh-interval", 0);
    dut->refresh_length = number("--refresh-length", 0);
    dut->prefetch = number("--prefetch", 1);
    dut->epsilon = number("--epsilon", 1);
    for (int i = 0; i < 4; ++i) tick();

    const auto weights = read_file(options["--weights"]);
    dut->load_we = 1;
    for (size_t beat = 0; beat * lanes < weights.size(); ++beat) {
        dut->load_addr = beat;
        put_bytes(dut->load_data, &weights[beat * lanes], lanes);
        tick();
    }
    dut->load_we = 0;
    const auto program = read_file(options["--program"]);
    dut->prog_we = 1;
    for (size_t i = 0; i * 20 < program.size(); ++i) {
        dut->prog_addr = i;
        put_bytes(dut->prog_data, &program[i * 20], 20);
        tick();
    }
    dut->prog_we = 0;
    dut->rst_n = 1;
    tick();

    std::vector<int> tokens;
    std::stringstream prompt(options["--prompt"]);
    for (std::string part; std::getline(prompt, part, ',');) tokens.push_back(std::stoi(part));
    const size_t prompt_length = tokens.size();
    const size_t total = prompt_length + number("--generate", 0);
    const bool all_logits = number("--all-logits", 1);
    // Cycle counts do not depend on data, so a measurement may start late in the context
    // without filling the key-value memory first.
    const size_t first_position = number("--start-position", 0);
    std::ofstream logits(options["--logits"], std::ios::binary);
    std::ofstream stats(options["--stats"]);

    // The last generated token is reported but never fed back in.
    const size_t steps = total > prompt_length ? total - 1 : total;
    for (size_t position = 0; position < steps; ++position) {
        const bool more = position + 1 >= prompt_length;
        dut->token = tokens[position];
        dut->position = first_position + position;
        dut->want_logits = more || all_logits;
        dut->start = 1;
        std::map<int, Counters> per_pc;
        std::vector<int16_t> row;
        const uint64_t begin = cycles;
        uint64_t limit = cycles + 200000000ULL;
        do {
            tick();
            dut->start = 0;
            if (dut->stat_active) {
                Counters& c = per_pc[dut->stat_pc];
                ++c.cycles;
                c.busy += dut->stat_array_busy;
                c.stall_memory += dut->stat_stall_memory;
                c.stall_drain += dut->stat_stall_drain;
            }
            if (dut->logit_valid) {
                if (dut->logit_index != row.size()) {
                    std::cerr << "logits out of order\n";
                    return 3;
                }
                row.push_back(static_cast<int16_t>(dut->logit_data));
            }
            if (cycles > limit) {
                std::cerr << "the chip hangs at position " << position << "\n";
                return 4;
            }
        } while (!dut->done);
        logits.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(int16_t));
        stats << first_position + position << ' ' << tokens[position] << ' ' << cycles - begin;
        for (const auto& [pc, c] : per_pc)
            stats << ' ' << pc << ':' << c.cycles << ':' << c.busy << ':' << c.stall_memory << ':'
                  << c.stall_drain;
        stats << '\n';
        if (more && tokens.size() < total) {
            tokens.push_back(dut->best_token);
            std::cout << dut->best_token << std::endl;
        }
    }
    dut->final();
    return 0;
}
