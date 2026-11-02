// SupRB C++ — example: load a model written by suprb.json.dump() (Python or C++)
// and predict a CSV file.  Usage: suprb_predict <model.json> <X.csv> <out.csv>
#include <fstream>
#include <iostream>
#include <sstream>

#include "suprb/json.hpp"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <model.json> <X.csv> <out.csv>\n";
        return 2;
    }
    try {
        const auto model = suprb::json::load(argv[1]);
        std::ifstream f(argv[2]);
        if (!f) throw std::runtime_error(std::string("cannot open ") + argv[2]);
        std::vector<std::vector<double>> rows;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<double> r;
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, ',')) r.push_back(std::stod(cell));
            rows.push_back(std::move(r));
        }
        const auto pred = model.predict(suprb::Matrix::from_rows(rows));
        std::ofstream out(argv[3]);
        out.precision(17);
        for (double v : pred) out << v << '\n';
        std::cout << "rules: " << model.pool.size() << ", predictions: " << pred.size() << '\n';
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
