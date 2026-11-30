// SupRB C++ — a tiny JSON value type plus the SupRB model (de)serialisation.
//
// The file layout produced by `dump()` mirrors `suprb.json.dump()` of the
// Python reference implementation:
//
//   { "elitist": { "complexity_": int, "error_": float, "fitness_": float | [float, ...] },
//     "config":  { flat sklearn-style parameter names, e.g. "rule_discovery__n_iter": 1000,
//                  components as "class:<python.module.ClassName>" },
//     "pool":    [ { "error_", "experience_", "match": {"bounds": "<json string>"},
//                    "is_fitted_", "model": {"coef_": "<json string>", "intercept_"} }, ... ],
//     "input_space": "<json string>",
//     "default_rule": { rule as in "pool" }   (only if config "default_rule" is not "zero"),
//     "task": { "type": "classification", "n_classes": int }   (only for classification;
//              the rules' "model" is then {"class_proba_": "<json string>"}) }
//
// As in Python, nested arrays are stored as JSON *strings* and the pool only
// contains the rules of the elitist (Python performs `_cleanup()` before dumping).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "suprb/features.hpp"
#include "suprb/matrix.hpp"
#include "suprb/prediction.hpp"
#include "suprb/task.hpp"

namespace suprb {

class JsonValue {
public:
    enum class Type { Null, Bool, Int, Double, String, Array, Object };
    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;  // insertion ordered

    JsonValue() = default;
    JsonValue(std::nullptr_t) {}
    JsonValue(bool b) : type_(Type::Bool), b_(b) {}
    JsonValue(int v) : type_(Type::Int), i_(v) {}
    JsonValue(long v) : type_(Type::Int), i_(v) {}
    JsonValue(long long v) : type_(Type::Int), i_(v) {}
    JsonValue(unsigned v) : type_(Type::Int), i_(static_cast<int64_t>(v)) {}
    JsonValue(unsigned long v) : type_(Type::Int), i_(static_cast<int64_t>(v)) {}
    JsonValue(unsigned long long v) : type_(Type::Int), i_(static_cast<int64_t>(v)) {}
    JsonValue(double d) : type_(Type::Double), d_(d) {}
    JsonValue(const char* s) : type_(Type::String), s_(s) {}
    JsonValue(std::string s) : type_(Type::String), s_(std::move(s)) {}
    JsonValue(Array a) : type_(Type::Array), a_(std::make_shared<Array>(std::move(a))) {}
    JsonValue(Object o) : type_(Type::Object), o_(std::make_shared<Object>(std::move(o))) {}

    static JsonValue array() { return JsonValue(Array{}); }
    static JsonValue object() { return JsonValue(Object{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::Double; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool() const;
    int64_t as_int() const;
    double as_double() const;
    const std::string& as_string() const;
    const Array& as_array() const;
    Array& as_array();
    const Object& as_object() const;
    Object& as_object();

    /// Object access; `operator[]` inserts if missing.
    JsonValue& operator[](const std::string& key);
    const JsonValue& at(const std::string& key) const;
    bool contains(const std::string& key) const;
    void push_back(JsonValue v);

    /// Serialise. indent < 0: single line with Python's default separators
    /// (", " and ": "), i.e. byte-compatible with `json.dumps`.
    std::string dump(int indent = -1) const;

    static JsonValue parse(const std::string& text);

private:
    void dump_impl(std::string& out, int indent, int depth) const;

    Type type_ = Type::Null;
    bool b_ = false;
    int64_t i_ = 0;
    double d_ = 0.0;
    std::string s_;
    std::shared_ptr<Array> a_;
    std::shared_ptr<Object> o_;
};

/// Formats a double exactly like Python's `repr(float)` (shortest round-trip,
/// fixed notation for 1e-4 <= |x| < 1e16, otherwise scientific, "Infinity"/"NaN"
/// like `json.dumps`).
std::string format_double_python(double v);

/// Flat, insertion-ordered parameter map used for the "config" section.
class Config {
public:
    void add(const std::string& key, JsonValue value) { entries_.emplace_back(key, std::move(value)); }
    const std::vector<std::pair<std::string, JsonValue>>& entries() const { return entries_; }

private:
    std::vector<std::pair<std::string, JsonValue>> entries_;
};

/// Base of every configurable component (rule fitness, operators, optimizers ...).
/// `class_name()` returns the fully qualified name of the Python counterpart so
/// that exported configs are recognisable by suprb tooling.
struct Component {
    virtual ~Component() = default;
    virtual std::string class_name() const = 0;
    virtual void write_params(Config& /*cfg*/, const std::string& /*prefix*/) const {}
};

/// Writes `comp` under `key` the way sklearn's `get_params(deep=True)` does:
/// nested params first ("key__param"), then "key": "class:...". nullptr -> "NoneType".
void write_component(Config& cfg, const std::string& key, const Component* comp);

namespace detail {
/// Appends `sub` to `out`, ordered like sklearn's top-level get_params(deep=True).
void append_sorted_top_level(Config& out, const Config& sub);
}  // namespace detail

class SupRB;
class Solution;
class Rule;

namespace json {

/// Serialises a fitted model (see file header for the format). Returns the JSON
/// document and writes it to `filename` unless it is empty.
JsonValue dump(const SupRB& model, const std::string& filename, int indent = -1);

/// A light-weight predictor restored from a file written by `dump()` (or by the
/// Python implementation). It contains the elitist's rules and the mixing model.
class LoadedModel {
public:
    /// Same as SupRB::predict (including the optional report and stderr warning).
    /// Classification: the class codes.
    Vector predict(const Matrix& X, PredictionReport* report = nullptr) const;
    /// Classification only: class probabilities.
    Matrix predict_proba(const Matrix& X, PredictionReport* report = nullptr) const;

    std::vector<std::shared_ptr<Rule>> pool;
    std::shared_ptr<const Rule> default_rule;  // null (prediction 0) if the file has none
    Bounds input_space;
    std::shared_ptr<const FeatureSchema> schema;  // null unless the model has categorical features
    double elitist_error = 0.0;
    int64_t elitist_complexity = 0;
    JsonValue elitist_fitness;  // number (single-objective) or array (multi-objective)
    JsonValue config;
    double experience_weight = 1.0;
    BoundsPolicy bounds_policy;  // config "oob_tolerance" / "out_of_bounds", C++ defaults if absent
    bool print_warnings = true;  // print predict() warnings on stderr
    Task task;                   // top-level "task"; regression if absent

private:
    Vector predict_impl(const Matrix& X, PredictionReport* report, Matrix* proba) const;
};

LoadedModel load(const std::string& filename);
LoadedModel load_from_string(const std::string& text);

}  // namespace json
}  // namespace suprb
