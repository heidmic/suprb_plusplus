// SupRB C++ — example: fit on a CSV file (last column = target) and export JSON.
//
//   suprb_example <train.csv> <model.json> [predict.csv predictions.csv]
//                 [--spea2] [--ns] [--seed N] [--iter N] [--no-scale]
//
// SupRB expects inputs min-max scaled to [-1, 1] and a standardised target.
// By default the example fits both scalings on the training file, trains on the
// scaled data, writes the fitted scaling next to the model (<model.json>.scaling)
// and reports predictions in the original target units. Pass --no-scale if the
// CSV files are already scaled.
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "suprb/scaling.hpp"
#include "suprb/suprb.hpp"

using namespace suprb;

static void read_csv(const std::string& path, Matrix& X, Vector* y) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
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
    if (y) {
        y->clear();
        for (auto& r : rows) {
            y->push_back(r.back());
            r.pop_back();
        }
    }
    X = Matrix::from_rows(rows);
}

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    bool spea2 = false, ns = false, scale = true;
    uint64_t seed = 42;
    size_t n_iter = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--spea2") spea2 = true;
        else if (a == "--ns") ns = true;
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--iter" && i + 1 < argc) n_iter = std::stoul(argv[++i]);
        else if (a == "--no-scale") scale = false;
        else pos.push_back(a);
    }
    if (pos.size() != 2 && pos.size() != 4) {
        std::cerr << "usage: " << argv[0]
                  << " <train.csv> <model.json> [predict.csv predictions.csv] [--spea2] [--ns] [--seed N] [--iter N] [--no-scale]\n";
        return 2;
    }
    try {
        Matrix X;
        Vector y;
        read_csv(pos[0], X, &y);
        scaling::MinMaxScaler x_scaler;
        scaling::StandardScaler y_scaler;
        if (scale) {
            X = x_scaler.fit_transform(X);
            y = y_scaler.fit_transform(y);
            std::ofstream sf(pos[1] + ".scaling");
            if (!sf) throw std::runtime_error("cannot write " + pos[1] + ".scaling");
            scaling::write(sf, x_scaler, y_scaler);
        }

        SupRB model;
        if (ns) model.rule_discovery = std::make_shared<rd::NoveltySearch>();
        else model.rule_discovery = std::make_shared<rd::ES1xLambda>(1000, 20, '&', 146);
        if (spea2) model.solution_composition = std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>();
        else model.solution_composition = std::make_shared<sc::GeneticAlgorithm>();
        model.n_iter = n_iter;
        model.random_state = seed;
        model.n_jobs = -1;
        model.fit(X, y);

        json::dump(model, pos[1]);
        if (pos.size() == 4) {
            Matrix Xp;
            read_csv(pos[2], Xp, nullptr);
            Vector p = scale ? y_scaler.inverse_transform(model.predict(x_scaler.transform(Xp))) : model.predict(Xp);
            std::ofstream out(pos[3]);
            out.precision(17);
            for (double v : p) out << v << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
