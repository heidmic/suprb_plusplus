// SupRB C++ — example: load a model written by suprb.json.dump() (Python or C++)
// and predict a CSV file.
//
//   suprb_predict <model.json> <X.csv> <out.csv> [scaling]
//
// With a scaling file (written by suprb_example as <model.json>.scaling) the raw
// inputs are scaled like the training data and predictions are returned in the
// original target units; without it X.csv must already be scaled.
#include <fstream>
#include <iostream>
#include <sstream>

#include "suprb/json.hpp"
#include "suprb/scaling.hpp"

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: " << argv[0] << " <model.json> <X.csv> <out.csv> [scaling]\n";
        return 2;
    }
    try {
        const auto model = suprb::json::load(argv[1]);
        std::ifstream f(argv[2]);
        if (!f) throw std::runtime_error(std::string("cannot open ") + argv[2]);
        std::vector<std::vector<double>> rows;
        std::string line;
        bool header_skipped = false;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<double> r;
            std::stringstream ss(line);
            std::string cell;
            try {
                while (std::getline(ss, cell, ',')) r.push_back(std::stod(cell));
            } catch (const std::invalid_argument&) {
                if (rows.empty() && !header_skipped) {  // a non-numeric first line is a header
                    header_skipped = true;
                    continue;
                }
                throw;
            }
            rows.push_back(std::move(r));
        }
        suprb::Matrix X = suprb::Matrix::from_rows(rows);
        suprb::Vector pred;
        if (argc == 5) {
            std::ifstream sf(argv[4]);
            if (!sf) throw std::runtime_error(std::string("cannot open ") + argv[4]);
            suprb::scaling::MinMaxScaler x_scaler;
            suprb::scaling::StandardScaler y_scaler;
            suprb::scaling::read(sf, x_scaler, y_scaler);
            pred = y_scaler.inverse_transform(model.predict(x_scaler.transform(X)));
        } else {
            pred = model.predict(X);
        }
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
