#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "suprb/json.hpp"
#include "suprb/suprb.hpp"

namespace suprb {

// ================================================================ JsonValue
namespace {
[[noreturn]] void type_error(const char* what) { throw std::runtime_error(std::string("JsonValue: not a ") + what); }
}  // namespace

bool JsonValue::as_bool() const {
    if (type_ != Type::Bool) type_error("bool");
    return b_;
}
int64_t JsonValue::as_int() const {
    if (type_ == Type::Int) return i_;
    if (type_ == Type::Double) return static_cast<int64_t>(d_);
    if (type_ == Type::Bool) return b_ ? 1 : 0;
    type_error("number");
}
double JsonValue::as_double() const {
    if (type_ == Type::Double) return d_;
    if (type_ == Type::Int) return static_cast<double>(i_);
    if (type_ == Type::Bool) return b_ ? 1.0 : 0.0;
    type_error("number");
}
const std::string& JsonValue::as_string() const {
    if (type_ != Type::String) type_error("string");
    return s_;
}
const JsonValue::Array& JsonValue::as_array() const {
    if (type_ != Type::Array) type_error("array");
    return *a_;
}
JsonValue::Array& JsonValue::as_array() {
    if (type_ != Type::Array) type_error("array");
    return *a_;
}
const JsonValue::Object& JsonValue::as_object() const {
    if (type_ != Type::Object) type_error("object");
    return *o_;
}
JsonValue::Object& JsonValue::as_object() {
    if (type_ != Type::Object) type_error("object");
    return *o_;
}

JsonValue& JsonValue::operator[](const std::string& key) {
    if (type_ == Type::Null) *this = object();
    auto& o = as_object();
    for (auto& [k, v] : o)
        if (k == key) return v;
    o.emplace_back(key, JsonValue());
    return o.back().second;
}

const JsonValue& JsonValue::at(const std::string& key) const {
    for (const auto& [k, v] : as_object())
        if (k == key) return v;
    throw std::out_of_range("JsonValue: missing key '" + key + "'");
}

bool JsonValue::contains(const std::string& key) const {
    if (type_ != Type::Object) return false;
    for (const auto& kv : *o_)
        if (kv.first == key) return true;
    return false;
}

void JsonValue::push_back(JsonValue v) {
    if (type_ == Type::Null) *this = array();
    as_array().push_back(std::move(v));
}

std::string format_double_python(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";

    // Shortest round-trip digits in scientific form: "-d.ddde+XX".
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string sci(buf, res.ptr);
    const bool neg = sci[0] == '-';
    if (neg) sci.erase(0, 1);
    const size_t epos = sci.find('e');
    std::string mant = sci.substr(0, epos);
    const int exp10 = std::stoi(sci.substr(epos + 1));
    std::string digits;
    for (char c : mant)
        if (c != '.') digits += c;
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();

    std::string out;
    if (exp10 >= -4 && exp10 < 16) {
        // fixed notation (Python repr rule)
        if (exp10 >= 0) {
            if (digits.size() <= static_cast<size_t>(exp10) + 1) {
                out = digits + std::string(exp10 + 1 - digits.size(), '0') + ".0";
            } else {
                out = digits.substr(0, exp10 + 1) + "." + digits.substr(exp10 + 1);
            }
        } else {
            out = "0." + std::string(-exp10 - 1, '0') + digits;
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += eb;
    }
    return neg ? "-" + out : out;
}

namespace {
void dump_string(std::string& out, const std::string& s) {
    // Like Python's json.dumps(ensure_ascii=True).
    out += '"';
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20 || c >= 0x80) {
                    // decode UTF-8 to a code point (best effort) and escape it
                    uint32_t cp = c;
                    int extra = 0;
                    if (c >= 0xF0) { cp = c & 0x07; extra = 3; }
                    else if (c >= 0xE0) { cp = c & 0x0F; extra = 2; }
                    else if (c >= 0xC0) { cp = c & 0x1F; extra = 1; }
                    for (int k = 0; k < extra && i + 1 < s.size(); ++k) cp = (cp << 6) | (s[++i] & 0x3F);
                    auto esc = [&](uint32_t u) {
                        char b[16];
                        std::snprintf(b, sizeof(b), "\\u%04x", u);
                        out += b;
                    };
                    if (cp >= 0x10000) {
                        cp -= 0x10000;
                        esc(0xD800 + (cp >> 10));
                        esc(0xDC00 + (cp & 0x3FF));
                    } else {
                        esc(cp);
                    }
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}
}  // namespace

void JsonValue::dump_impl(std::string& out, int indent, int depth) const {
    auto newline = [&](int d) {
        if (indent >= 0) {
            out += '\n';
            out.append(static_cast<size_t>(indent * d), ' ');
        }
    };
    const char* item_sep = indent >= 0 ? "," : ", ";
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += b_ ? "true" : "false"; break;
        case Type::Int: out += std::to_string(i_); break;
        case Type::Double: out += format_double_python(d_); break;
        case Type::String: dump_string(out, s_); break;
        case Type::Array: {
            if (a_->empty()) {
                out += "[]";
                break;
            }
            out += '[';
            for (size_t i = 0; i < a_->size(); ++i) {
                if (i) out += item_sep;
                newline(depth + 1);
                (*a_)[i].dump_impl(out, indent, depth + 1);
            }
            newline(depth);
            out += ']';
            break;
        }
        case Type::Object: {
            if (o_->empty()) {
                out += "{}";
                break;
            }
            out += '{';
            for (size_t i = 0; i < o_->size(); ++i) {
                if (i) out += item_sep;
                newline(depth + 1);
                dump_string(out, (*o_)[i].first);
                out += ": ";
                (*o_)[i].second.dump_impl(out, indent, depth + 1);
            }
            newline(depth);
            out += '}';
            break;
        }
    }
}

std::string JsonValue::dump(int indent) const {
    std::string out;
    dump_impl(out, indent, 0);
    return out;
}

// ---------------------------------------------------------------- parser
namespace {
/// Recursive-descent parser for the JSON dialect written by Python's json module
/// (standard JSON plus NaN / Infinity / -Infinity). Object key order is preserved.
class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}

    JsonValue parse_document() {
        JsonValue v = value();
        ws();
        if (p_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(p_) + ": " + msg);
    }
    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    /// Skips whitespace and consumes `c` if it is the next character.
    bool accept(char c) {
        ws();
        if (p_ < s_.size() && s_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }
    bool consume(const char* lit) {
        const size_t n = std::char_traits<char>::length(lit);
        if (s_.compare(p_, n, lit) == 0) {
            p_ += n;
            return true;
        }
        return false;
    }
    JsonValue value() {
        ws();
        if (p_ >= s_.size()) fail("unexpected end");
        const char c = s_[p_];
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return JsonValue(string());
        if (consume("true")) return JsonValue(true);
        if (consume("false")) return JsonValue(false);
        if (consume("null")) return JsonValue(nullptr);
        if (consume("NaN")) return JsonValue(std::numeric_limits<double>::quiet_NaN());
        if (consume("Infinity")) return JsonValue(std::numeric_limits<double>::infinity());
        if (consume("-Infinity")) return JsonValue(-std::numeric_limits<double>::infinity());
        return number();
    }
    JsonValue object() {
        ++p_;  // '{'
        JsonValue o = JsonValue::object();
        if (accept('}')) return o;
        do {
            ws();
            if (p_ >= s_.size() || s_[p_] != '"') fail("expected key");
            std::string k = string();
            if (!accept(':')) fail("expected ':'");
            o.as_object().emplace_back(std::move(k), value());
        } while (accept(','));
        if (!accept('}')) fail("expected ',' or '}'");
        return o;
    }
    JsonValue array() {
        ++p_;  // '['
        JsonValue a = JsonValue::array();
        if (accept(']')) return a;
        do {
            a.as_array().push_back(value());
        } while (accept(','));
        if (!accept(']')) fail("expected ',' or ']'");
        return a;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad hex digit");
        }
        return v;
    }
    std::string string() {
        ++p_;
        std::string out;
        while (true) {
            if (p_ >= s_.size()) fail("unterminated string");
            const char c = s_[p_++];
            if (c == '"') return out;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p_ >= s_.size()) fail("bad escape");
            const char e = s_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && consume("\\u")) {
                        const uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
    JsonValue number() {
        const size_t start = p_;
        if (p_ < s_.size() && (s_[p_] == '-' || s_[p_] == '+')) ++p_;
        bool is_float = false;
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c >= '0' && c <= '9') ++p_;
            else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                is_float = true;
                ++p_;
            } else break;
        }
        const std::string tok = s_.substr(start, p_ - start);
        if (tok.empty() || tok == "-") fail("invalid value");
        if (!is_float) {
            int64_t iv = 0;
            auto r = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
            if (r.ec == std::errc() && r.ptr == tok.data() + tok.size()) return JsonValue(static_cast<long long>(iv));
        }
        double dv = 0.0;
        auto r = std::from_chars(tok.data(), tok.data() + tok.size(), dv);
        if (r.ec != std::errc() || r.ptr != tok.data() + tok.size()) fail("invalid number '" + tok + "'");
        return JsonValue(dv);
    }

    const std::string& s_;
    size_t p_ = 0;
};
}  // namespace

JsonValue JsonValue::parse(const std::string& text) { return Parser(text).parse_document(); }

// ================================================================ config helpers
namespace {
/// Reorders `entries` (all starting with `prefix`) like sklearn's get_params(deep=True):
/// groups by the parameter name directly below `prefix`, sorted alphabetically,
/// keeping the internal order of every group (nested params, then the component).
void append_sorted(Config& out, const Config& sub, const std::string& prefix) {
    std::vector<std::pair<std::string, std::vector<const std::pair<std::string, JsonValue>*>>> groups;
    for (const auto& e : sub.entries()) {
        std::string rest = e.first.substr(prefix.size());
        const size_t sep = rest.find("__");
        const std::string name = sep == std::string::npos ? rest : rest.substr(0, sep);
        auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.first == name; });
        if (it == groups.end()) {
            groups.emplace_back(name, std::vector<const std::pair<std::string, JsonValue>*>{});
            it = std::prev(groups.end());
        }
        it->second.push_back(&e);
    }
    std::stable_sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& g : groups)
        for (const auto* e : g.second) out.add(e->first, e->second);
}
}  // namespace

void write_component(Config& cfg, const std::string& key, const Component* comp) {
    if (!comp) {
        cfg.add(key, "NoneType");
        return;
    }
    Config sub;
    comp->write_params(sub, key + "__");
    append_sorted(cfg, sub, key + "__");
    cfg.add(key, "class:" + comp->class_name());
}

namespace detail {
void append_sorted_top_level(Config& out, const Config& sub) { append_sorted(out, sub, ""); }
}  // namespace detail

// ================================================================ model (de)serialisation
namespace json {

namespace {
JsonValue vector_to_json(const Vector& v) {
    JsonValue a = JsonValue::array();
    for (double d : v) a.push_back(d);
    return a;
}

JsonValue bounds_to_json(const Bounds& b) {
    JsonValue a = JsonValue::array();
    for (size_t i = 0; i < b.dims(); ++i) a.push_back(JsonValue::Array{JsonValue(b.lower[i]), JsonValue(b.upper[i])});
    return a;
}

Vector vector_from_json(const JsonValue& a) {
    Vector v;
    for (const auto& x : a.as_array()) v.push_back(x.as_double());
    return v;
}

Bounds bounds_from_json(const JsonValue& a) {
    Bounds b;
    for (const auto& row : a.as_array()) {
        const auto& r = row.as_array();
        if (r.size() != 2) throw std::runtime_error("bounds: expected [lower, upper] pairs");
        b.lower.push_back(r[0].as_double());
        b.upper.push_back(r[1].as_double());
    }
    return b;
}

// Rule layout follows suprb.json: bounds and coef_ are nested JSON *strings*
// (numpy arrays dumped by the reference). Mixed rules add "categories"
// (allowed codes per categorical feature) and "category_coef_". Classification
// rules store their class frequencies as "class_proba_" (a JSON string, like
// coef_) instead of coef_ / intercept_ / category_coef_.
JsonValue rule_to_json(const Rule& r) {
    JsonValue jr = JsonValue::object();
    jr["error_"] = r.error;
    jr["experience_"] = r.experience;
    JsonValue match = JsonValue::object();
    match["bounds"] = bounds_to_json(r.bounds).dump();
    if (r.schema) {
        JsonValue cats = JsonValue::array();
        for (const auto& m : r.categories) {
            JsonValue members = JsonValue::array();
            for (uint32_t c : m.members()) members.push_back(c);
            cats.push_back(members);
        }
        match["categories"] = cats;
    }
    jr["match"] = match;
    jr["is_fitted_"] = r.is_fitted;
    JsonValue m = JsonValue::object();
    if (r.n_classes) {
        m["class_proba_"] = vector_to_json(r.proba).dump();
        jr["model"] = m;
        return jr;
    }
    m["coef_"] = vector_to_json(r.model.coef).dump();
    m["intercept_"] = r.model.intercept;
    if (r.schema) {
        JsonValue cc = JsonValue::array();
        for (const auto& v : r.category_coef) cc.push_back(vector_to_json(v));
        m["category_coef_"] = cc;
    }
    jr["model"] = m;
    return jr;
}

JsonValue schema_to_json(const FeatureSchema& s) {
    JsonValue fs = JsonValue::object();
    JsonValue idx = JsonValue::array(), card = JsonValue::array();
    for (size_t j : s.categorical) idx.push_back(static_cast<unsigned long long>(j));
    for (uint32_t k : s.cardinality) card.push_back(k);
    fs["categorical_features"] = idx;
    fs["cardinalities"] = card;
    fs["unknown_category"] = to_string(s.unknown);
    return fs;
}

SchemaPtr schema_from_json(const JsonValue& fs, size_t n_features) {
    std::vector<size_t> idx;
    std::vector<uint32_t> card;
    for (const auto& v : fs.at("categorical_features").as_array()) {
        if (v.as_int() < 0) throw std::runtime_error("json::load: negative categorical feature index");
        idx.push_back(static_cast<size_t>(v.as_int()));
    }
    for (const auto& v : fs.at("cardinalities").as_array()) {
        if (v.as_int() < 1) throw std::runtime_error("json::load: cardinality must be >= 1");
        card.push_back(static_cast<uint32_t>(v.as_int()));
    }
    try {
        return std::make_shared<const FeatureSchema>(n_features, idx, card,
                                                     unknown_category_from_string(fs.at("unknown_category").as_string()));
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("json::load: invalid feature_schema: ") + e.what());
    }
}

/// Parses one rule and validates it against the schema (if any); malformed input throws.
RulePtr rule_from_json(const JsonValue& jr, const std::shared_ptr<const Bounds>& input_space, const SchemaPtr& schema,
                       uint32_t n_classes) {
    auto r = std::make_shared<Rule>();
    r->bounds = bounds_from_json(JsonValue::parse(jr.at("match").at("bounds").as_string()));
    r->input_space = input_space;
    r->error = jr.at("error_").as_double();
    r->experience = jr.at("experience_").as_double();
    r->is_fitted = jr.contains("is_fitted_") ? jr.at("is_fitted_").as_bool() : true;
    if (n_classes) {
        r->n_classes = n_classes;
        r->proba = vector_from_json(JsonValue::parse(jr.at("model").at("class_proba_").as_string()));
        if (r->proba.size() != n_classes) throw std::runtime_error("json::load: class_proba_ has the wrong length");
    } else {
        r->model.coef = vector_from_json(JsonValue::parse(jr.at("model").at("coef_").as_string()));
        r->model.intercept = jr.at("model").at("intercept_").as_double();
        if (r->bounds.dims() != r->model.coef.size())
            throw std::runtime_error("json::load: bounds/coef dimension mismatch");
    }
    if (!schema) return r;

    const FeatureSchema& S = *schema;
    if (r->bounds.dims() != S.n_features) throw std::runtime_error("json::load: rule/schema dimension mismatch");
    const auto& cats = jr.at("match").at("categories").as_array();
    static const JsonValue::Array kNoCoef;
    const auto& cc = n_classes ? kNoCoef : jr.at("model").at("category_coef_").as_array();
    if (cats.size() != S.n_categorical() || (!n_classes && cc.size() != S.n_categorical()))
        throw std::runtime_error("json::load: rule has the wrong number of category sets");
    r->schema = schema;
    for (size_t p = 0; p < S.n_categorical(); ++p) {
        CategoryMask mask(S.cardinality[p]);
        for (const auto& c : cats[p].as_array()) {
            const int64_t code = c.as_int();
            if (code < 0 || code >= static_cast<int64_t>(S.cardinality[p]))
                throw std::runtime_error("json::load: category code out of range");
            mask.set(static_cast<uint32_t>(code));
        }
        if (mask.none()) throw std::runtime_error("json::load: empty category set");
        r->categories.push_back(std::move(mask));
        if (n_classes) continue;
        Vector v = vector_from_json(cc[p]);
        if (v.size() != S.cardinality[p]) throw std::runtime_error("json::load: category_coef_ has the wrong length");
        r->category_coef.push_back(std::move(v));
    }
    return r;
}
}  // namespace

JsonValue dump(const SupRB& model, const std::string& filename, int indent) {
    if (!model.is_fitted()) throw std::logic_error("json::dump: model is not fitted");
    const Solution& el = model.elitist();

    JsonValue doc = JsonValue::object();

    // ---- elitist
    JsonValue elitist = JsonValue::object();
    elitist["complexity_"] = el.complexity;
    elitist["error_"] = el.error;
    if (el.fitness_fn && el.fitness_fn->is_multi_objective()) elitist["fitness_"] = vector_to_json(el.objectives);
    else elitist["fitness_"] = el.fitness;
    doc["elitist"] = elitist;

    // ---- config
    JsonValue config = JsonValue::object();
    const Config cfg = model.get_config();
    for (const auto& [k, v] : cfg.entries()) config.as_object().emplace_back(k, v);
    doc["config"] = config;

    // ---- pool (only the elitist's rules, like Python's _cleanup())
    JsonValue pool = JsonValue::array();
    if (el.pool && el.genome.size() == el.pool->size()) {
        for (const Rule* r : el.subpopulation()) pool.push_back(rule_to_json(*r));
    }
    doc["pool"] = pool;
    doc["input_space"] = bounds_to_json(model.input_space()).dump();
    if (const auto& s = model.schema()) doc["feature_schema"] = schema_to_json(*s);
    // Only for classification: regression files keep the reference format.
    if (model.fitted_task().is_classification()) {
        JsonValue task = JsonValue::object();
        task["type"] = to_string(Task::Type::Classification);
        task["n_classes"] = model.fitted_task().n_classes;
        doc["task"] = task;
    }
    // Like the config entry, only for non-zero defaults (a missing entry means 0).
    if (model.default_rule != DefaultRule::Zero && model.default_rule_model())
        doc["default_rule"] = rule_to_json(*model.default_rule_model());

    if (!filename.empty()) {
        std::ofstream f(filename, std::ios::binary);
        if (!f) throw std::runtime_error("json::dump: cannot open '" + filename + "'");
        f << doc.dump(indent);
        if (!f) throw std::runtime_error("json::dump: write failed for '" + filename + "'");
    }
    return doc;
}

LoadedModel load_from_string(const std::string& text) {
    const JsonValue doc = JsonValue::parse(text);
    LoadedModel m;
    m.config = doc.at("config");
    m.input_space = bounds_from_json(JsonValue::parse(doc.at("input_space").as_string()));

    const JsonValue& el = doc.at("elitist");
    m.elitist_error = el.at("error_").as_double();
    m.elitist_complexity = el.at("complexity_").as_int();
    m.elitist_fitness = el.at("fitness_");

    const std::string mix_key = "solution_composition__init__mixing__experience_weight";
    if (m.config.contains(mix_key) && m.config.at(mix_key).is_number())
        m.experience_weight = m.config.at(mix_key).as_double();
    if (m.config.contains("oob_tolerance")) m.bounds_policy.tolerance = m.config.at("oob_tolerance").as_double();
    if (m.config.contains("out_of_bounds"))
        m.bounds_policy.mode = out_of_bounds_from_string(m.config.at("out_of_bounds").as_string());
    m.bounds_policy.validate();

    auto input_space = std::make_shared<const Bounds>(m.input_space);
    if (doc.contains("feature_schema")) m.schema = schema_from_json(doc.at("feature_schema"), m.input_space.dims());
    if (doc.contains("task")) {
        const JsonValue& t = doc.at("task");
        try {
            m.task.type = task_type_from_string(t.at("type").as_string());
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(std::string("json::load: ") + e.what());
        }
        if (m.task.is_classification()) {
            const int64_t k = t.at("n_classes").as_int();
            if (k < 2 || k > std::numeric_limits<uint32_t>::max())
                throw std::runtime_error("json::load: n_classes must be >= 2");
            m.task.n_classes = static_cast<uint32_t>(k);
        }
    }
    const uint32_t k = m.task.is_classification() ? m.task.n_classes : 0;
    for (const auto& jr : doc.at("pool").as_array()) m.pool.push_back(rule_from_json(jr, input_space, m.schema, k));
    if (doc.contains("default_rule"))
        m.default_rule = rule_from_json(doc.at("default_rule"), input_space, m.schema, k);
    return m;
}

LoadedModel load(const std::string& filename) {
    std::ifstream f(filename, std::ios::binary);
    if (!f) throw std::runtime_error("json::load: cannot open '" + filename + "'");
    std::stringstream ss;
    ss << f.rdbuf();
    return load_from_string(ss.str());
}

Vector LoadedModel::predict(const Matrix& X, PredictionReport* report) const { return predict_impl(X, report, nullptr); }

Matrix LoadedModel::predict_proba(const Matrix& X, PredictionReport* report) const {
    if (!task.is_classification()) throw std::logic_error("LoadedModel::predict_proba: the model is not a classifier");
    Matrix P;
    predict_impl(X, report, &P);
    return P;
}

Vector LoadedModel::predict_impl(const Matrix& X, PredictionReport* report, Matrix* proba) const {
    const size_t dims = !pool.empty() ? pool.front()->bounds.dims() : input_space.dims();
    if (dims != 0 && X.cols != dims)
        throw std::invalid_argument("LoadedModel::predict: X has " + std::to_string(X.cols) + " features, expected " +
                                    std::to_string(dims));
    std::vector<const Rule*> sub;
    sub.reserve(pool.size());
    for (const auto& r : pool) sub.push_back(r.get());
    ErrorExperienceHeuristic mixing(experience_weight);
    mixing.default_rule = default_rule;
    mixing.task = task;
    return predict_with_report(mixing, sub, X, input_space, schema.get(), bounds_policy, report, print_warnings, proba);
}

}  // namespace json
}  // namespace suprb
