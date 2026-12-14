#include "type/point.hpp"
#include "type/slope.hpp"
#include "matcher.hpp"
#include "short_matcher.hpp"
#include "theorem.hpp"
#include "problem.hpp"
#include "solver/ddar.hpp"
#include "profiler.hpp"
#include <iostream>
#include <map>
#include <vector>
#include <chrono>
#include <tuple>
#include <string>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <memory>
#include <algorithm>
#include <cmath>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "numerical_filter.hpp"
#include "fast_ddar_proto.hpp"

namespace py = pybind11;
using namespace std;

using StatementTokens = vector<string>;
using DepGraph = vector<tuple<StatementTokens, vector<StatementTokens>, string>>;

// Application 信息结构体
struct ApplicationInfo
{
    vector<string> premises;        // 前提
    vector<string> conclusions;     // 结论
    vector<size_t> proved_premises; // 已证明的前提索引
};

std::string join(const StatementTokens &tokens)
{
    std::ostringstream oss;
    for (size_t i = 0; i < tokens.size(); ++i)
    {
        if (i != 0)
            oss << " "; // 添加空格分隔符
        oss << tokens[i];
    }
    return oss.str();
}

// ===========================================================================
// simplify_ar 前后依赖图分析。
//   - detect_cycles: 在依赖图中查找循环论证（有向环），返回所有找到的环。
//     每个节点 = 语句字符串，边 node -> dep 表示 node 依赖 dep。正常证明图应为
//     DAG；若出现环，说明存在循环论证（A 依赖 B 且 B（传递）依赖 A）。
//   - dep_count_distribution: 统计每个节点的直接依赖数目分布，用于对比简化前后。
// ===========================================================================

// 从 DepGraph 构建邻接表：node 字符串 -> 其依赖 node 字符串列表。
static std::unordered_map<std::string, std::vector<std::string>>
build_adjacency(const DepGraph &graph)
{
    std::unordered_map<std::string, std::vector<std::string>> adj;
    for (const auto &entry : graph)
    {
        const std::string node = join(std::get<0>(entry));
        std::vector<std::string> deps;
        deps.reserve(std::get<1>(entry).size());
        for (const auto &dep : std::get<1>(entry))
        {
            deps.push_back(join(dep));
        }
        adj[node] = std::move(deps);
    }
    return adj;
}

// 用三色 DFS 查找有向环。发现回边（指向当前递归栈中节点）即提取环节。
// 返回去重后的环列表（每个环以其构成节点集合去重，避免同一环被多次报告）。
static std::vector<std::vector<std::string>>
detect_cycles(const std::unordered_map<std::string, std::vector<std::string>> &adj)
{
    enum Color
    {
        WHITE,
        GRAY,
        BLACK
    };
    std::unordered_map<std::string, int> color;
    std::vector<std::string> path; // 当前递归路径（栈）
    std::vector<std::vector<std::string>> cycles;
    std::unordered_set<std::string> reported; // 已报告环的规范化签名，去重

    std::function<void(const std::string &)> dfs = [&](const std::string &u)
    {
        color[u] = GRAY;
        path.push_back(u);

        auto it = adj.find(u);
        if (it != adj.end())
        {
            for (const std::string &v : it->second)
            {
                // 依赖节点可能不是图中的键（如初始前提），视为叶子跳过。
                if (adj.find(v) == adj.end())
                {
                    continue;
                }
                int c = color.count(v) ? color[v] : WHITE;
                if (c == WHITE)
                {
                    dfs(v);
                }
                else if (c == GRAY)
                {
                    // 找到回边 u -> v：环为 path 中从 v 开始到 u 结束的段。
                    auto start = std::find(path.begin(), path.end(), v);
                    std::vector<std::string> cycle(start, path.end());

                    // 规范化签名去重（按最小节点旋转 + 内容拼接）。
                    std::vector<std::string> sig = cycle;
                    auto minit = std::min_element(sig.begin(), sig.end());
                    std::rotate(sig.begin(), minit, sig.end());
                    std::string key;
                    for (const auto &s : sig)
                        key += s + " || ";
                    if (reported.insert(key).second)
                    {
                        cycles.push_back(std::move(cycle));
                    }
                }
            }
        }

        path.pop_back();
        color[u] = BLACK;
    };

    for (const auto &kv : adj)
    {
        if (!color.count(kv.first) || color[kv.first] == WHITE)
        {
            dfs(kv.first);
        }
    }
    return cycles;
}

// 完整打印依赖图：每个结论节点，及其推导规则、直接依赖列表。
static void print_dep_graph(const DepGraph &graph, const std::string &label)
{
    cout << "----- [dep_graph dump: " << label << "] (" << graph.size() << " nodes) -----" << endl;
    for (const auto &entry : graph)
    {
        const std::string node = join(std::get<0>(entry));
        const auto &deps = std::get<1>(entry);
        const std::string &reason = std::get<2>(entry);
        cout << node << "   [reason: " << reason << "]" << endl;
        for (const auto &dep : deps)
        {
            cout << "    <- " << join(dep) << endl;
        }
    }
    cout << "----------------------------------------------------------" << endl;
}

// 检测同一结论（谓词字符串）在图中出现多次、且依赖集合不同的情况。
// DepGraph 是 vector，不去重同名结论；若同一结论被证明了两次且依赖链不同，
// 说明存在冗余或互相矛盾的证明分支（例如 simplify_ar 改写后残留旧节点）。
// 返回值：每组重复结论对应其在 graph 中的下标列表（同组内依赖不完全相同）。
static std::vector<std::vector<size_t>>
detect_duplicate_nodes(const DepGraph &graph)
{
    std::unordered_map<std::string, std::vector<size_t>> occurrences;
    for (size_t i = 0; i < graph.size(); ++i)
    {
        occurrences[join(std::get<0>(graph[i]))].push_back(i);
    }

    auto dep_signature = [&](size_t idx)
    {
        std::vector<std::string> deps;
        for (const auto &dep : std::get<1>(graph[idx]))
            deps.push_back(join(dep));
        std::sort(deps.begin(), deps.end());
        return deps;
    };

    std::vector<std::vector<size_t>> duplicates;
    for (const auto &kv : occurrences)
    {
        if (kv.second.size() < 2)
            continue;

        const auto first_sig = dep_signature(kv.second[0]);
        bool differs = false;
        for (size_t k = 1; k < kv.second.size(); ++k)
        {
            if (dep_signature(kv.second[k]) != first_sig)
            {
                differs = true;
                break;
            }
        }
        if (differs)
            duplicates.push_back(kv.second);
    }
    return duplicates;
}

// 打印一个依赖图的分析结果：循环论证 + 依赖数目分布 + 重复结论（不同依赖）检测。
static void analyze_dep_graph(const DepGraph &graph, const std::string &label)
{
    auto adj = build_adjacency(graph);

    // node 字符串 -> 该结论的证明理由（reason），用于在环里标注每个节点由哪
    // 个阶段/规则得到（如 "AR Simplified" 来自 run_new 改写，"AR with Slope"
    // 是原生 AR）。这样看环就能立刻判断是哪个环节引入的回边。
    std::unordered_map<std::string, std::string> reason_of;
    for (const auto &entry : graph)
    {
        reason_of[join(std::get<0>(entry))] = std::get<2>(entry);
    }

    cout << "===== [dep_graph analysis: " << label << "] =====" << endl;
    cout << "nodes (proved statements): " << graph.size() << endl;

    // ---- 循环论证检测 ----
    auto cycles = detect_cycles(adj);
    if (cycles.empty())
    {
        cout << "cycles: none (graph is acyclic)" << endl;
    }
    else
    {
        cout << "cycles: " << cycles.size() << " circular-reasoning cycle(s) found!" << endl;
        for (size_t i = 0; i < cycles.size(); ++i)
        {
            cout << "  cycle #" << i << " (length " << cycles[i].size() << "):" << endl;
            for (const auto &node : cycles[i])
            {
                auto rit = reason_of.find(node);
                const std::string reason = (rit != reason_of.end()) ? rit->second : "?";
                cout << "    -> " << node << "   [reason: " << reason << "]" << endl;
                // 同时打印该节点的完整直接依赖，便于看清回边从哪条依赖闭合。
                auto ait = adj.find(node);
                if (ait != adj.end())
                {
                    for (const auto &dep : ait->second)
                    {
                        cout << "         dep: " << dep << endl;
                    }
                }
            }
            // 闭合回到起点，直观展示环。
            cout << "    -> " << cycles[i].front() << " (back to start)" << endl;
        }
    }

    // ---- 重复结论检测（同一谓词被不同依赖证明两次）----
    auto duplicates = detect_duplicate_nodes(graph);
    if (duplicates.empty())
    {
        cout << "duplicate conclusions: none" << endl;
    }
    else
    {
        cout << "duplicate conclusions: " << duplicates.size()
             << " statement(s) proved multiple times with different dependencies!" << endl;
        for (const auto &group : duplicates)
        {
            const std::string stmt = join(std::get<0>(graph[group[0]]));
            cout << "  statement: " << stmt << " (" << group.size() << " occurrences)" << endl;
            for (size_t idx : group)
            {
                const std::string &reason = std::get<2>(graph[idx]);
                cout << "    occurrence [reason: " << reason << "]" << endl;
                for (const auto &dep : std::get<1>(graph[idx]))
                {
                    cout << "      <- " << join(dep) << endl;
                }
            }
        }
    }

    // ---- 依赖数目分布 ----
    std::map<size_t, size_t> hist; // 依赖数 -> 节点个数
    size_t total_deps = 0;
    size_t max_deps = 0;
    for (const auto &entry : graph)
    {
        size_t n = std::get<1>(entry).size();
        ++hist[n];
        total_deps += n;
        max_deps = std::max(max_deps, n);
    }
    double mean = graph.empty() ? 0.0 : static_cast<double>(total_deps) / graph.size();
    cout << "dependency-count distribution (num_deps: num_nodes):" << endl;
    for (const auto &kv : hist)
    {
        cout << "  " << kv.first << ": " << kv.second << endl;
    }
    cout << "  [total_deps=" << total_deps << " max_deps=" << max_deps
         << " mean=" << mean << "]" << endl;

    // ---- 机器可读汇总（JSONL，一行一个 run）----
    // 以固定前缀 DEPGRAPH_JSONL 打头，分析脚本可用该前缀从混杂的 stdout/txt
    // 里精确过滤出这些行；其余人类可读输出不受影响。dep_hist 的键为「前提数」，
    // 值为「拥有该前提数的结论节点个数」，即前提（依赖）数分布。
    cout << "DEPGRAPH_JSONL {"
         << "\"label\":\"" << label << "\""
         << ",\"nodes\":" << graph.size()
         << ",\"cycles\":" << cycles.size()
         << ",\"duplicate_conclusions\":" << duplicates.size()
         << ",\"total_deps\":" << total_deps
         << ",\"max_deps\":" << max_deps
         << ",\"mean\":" << mean
         << ",\"dep_hist\":{";
    bool first = true;
    for (const auto &kv : hist)
    {
        if (!first)
            cout << ",";
        cout << "\"" << kv.first << "\":" << kv.second;
        first = false;
    }
    cout << "}}" << endl;

    cout << "=================================================" << endl;
}

// 将定理字符串列表转换为 CustomRule 列表
// 每个定理字符串格式: "rule_name|premise1_type arg1 arg2...,premise2_type arg1 arg2...|conclusion1_type arg1 arg2...,conclusion2_type arg1 arg2..."
vector<CustomRule> parse_custom_theorems(const vector<string> &theorem_strings)
{
    vector<CustomRule> rules;

    for (const auto &thm_str : theorem_strings)
    {
        CustomRule rule;

        // 按 | 分割: rule_name | premises | conclusions [| guards]
        size_t first_pipe = thm_str.find('|');
        size_t second_pipe = thm_str.find('|', first_pipe + 1);
        size_t third_pipe = thm_str.find('|', second_pipe + 1);

        if (first_pipe == string::npos || second_pipe == string::npos)
            continue;

        rule.name = thm_str.substr(0, first_pipe);
        rule.rule = rule.name;

        string premises_str = thm_str.substr(first_pipe + 1, second_pipe - first_pipe - 1);
        string conclusions_str, guards_str;
        if (third_pipe != string::npos) {
            conclusions_str = thm_str.substr(second_pipe + 1, third_pipe - second_pipe - 1);
            guards_str = thm_str.substr(third_pipe + 1);
        } else {
            conclusions_str = thm_str.substr(second_pipe + 1);
        }

        // 解析前提（用逗号分隔）
        stringstream premises_ss(premises_str);
        string premise;
        while (getline(premises_ss, premise, ','))
        {
            // 去除首尾空格
            premise.erase(0, premise.find_first_not_of(" \t\n\r"));
            premise.erase(premise.find_last_not_of(" \t\n\r") + 1);

            if (premise.empty())
                continue;

            // 解析单个谓词：type arg1 arg2 ...
            stringstream pred_ss(premise);
            vector<string> tokens;
            string token;
            while (pred_ss >> token)
                tokens.push_back(token);

            if (tokens.size() >= 2)
            {
                Stmt stmt;
                stmt.first = tokens[0];
                stmt.second = vector<string>(tokens.begin() + 1, tokens.end());
                rule.premises.push_back(stmt);
            }
        }

        // 解析结论（用逗号分隔）
        stringstream conclusions_ss(conclusions_str);
        string conclusion;
        while (getline(conclusions_ss, conclusion, ','))
        {
            // 去除首尾空格
            conclusion.erase(0, conclusion.find_first_not_of(" \t\n\r"));
            conclusion.erase(conclusion.find_last_not_of(" \t\n\r") + 1);

            if (conclusion.empty())
                continue;

            // 解析单个谓词：type arg1 arg2 ...
            stringstream pred_ss(conclusion);
            vector<string> tokens;
            string token;
            while (pred_ss >> token)
                tokens.push_back(token);

            if (tokens.size() >= 2)
            {
                Stmt stmt;
                stmt.first = tokens[0];
                stmt.second = vector<string>(tokens.begin() + 1, tokens.end());
                rule.conclusions.push_back(stmt);
            }
        }

        // 解析守卫谓词（可选第四段）：格式同前提，逗号分隔
        if (!guards_str.empty()) {
            stringstream guards_ss(guards_str);
            string guard;
            while (getline(guards_ss, guard, ',')) {
                guard.erase(0, guard.find_first_not_of(" \t\n\r"));
                guard.erase(guard.find_last_not_of(" \t\n\r") + 1);
                if (guard.empty()) continue;
                stringstream pred_ss(guard);
                vector<string> tokens;
                string token;
                while (pred_ss >> token)
                    tokens.push_back(token);
                if (tokens.size() >= 2) {
                    Stmt stmt;
                    stmt.first = tokens[0];
                    stmt.second = vector<string>(tokens.begin() + 1, tokens.end());
                    rule.guards.push_back(stmt);
                }
            }
        }

        if (!rule.premises.empty() && !rule.conclusions.empty())
            rules.push_back(rule);
    }

    return rules;
}

static py::list export_dependency_graph(
    const DDARSolver &solver, bool immutable_tokens,
    const std::unordered_set<std::string> &goal_predicates, bool goal_proofs_only)
{
    unordered_set<const Proof *> needed;
    const bool limit_to_proofs = goal_proofs_only && !solver.goals().empty();
    const bool limit_to_verdicts = !goal_predicates.empty() && solver.is_solved();
    if (limit_to_proofs)
    {
        vector<const Proof *> pending;
        unordered_set<string> unproved_predicates;
        for (const Proof *goal : solver.goals())
        {
            if (goal->is_proved())
            {
                pending.push_back(goal);
            }
            else
            {
                unproved_predicates.insert(goal->statement()->name());
            }
        }
        // Python can recognize an equivalent conclusion for a goal that
        // DDAR did not prove explicitly. Retain those facts and their proofs.
        if (!unproved_predicates.empty())
        {
            for (const Proof *proof : solver.checked_statements())
            {
                if (unproved_predicates.count(proof->statement()->name()))
                {
                    pending.push_back(proof);
                }
            }
        }
        while (!pending.empty())
        {
            const Proof *proof = pending.back();
            pending.pop_back();
            if (needed.insert(proof).second)
            {
                const auto deps = proof->get_dependencies();
                pending.insert(pending.end(), deps.begin(), deps.end());
            }
        }
    }
    else if (limit_to_verdicts)
    {
        needed.insert(solver.goals().begin(), solver.goals().end());
    }

    unordered_map<const Proof *, py::tuple> tokens;
    // Point names and predicate names recur throughout a dependency graph.
    unordered_map<string, py::str> token_strings;
    auto statement_tokens = [&tokens, &token_strings, immutable_tokens](const Proof *proof) -> py::object
    {
        auto it = tokens.find(proof);
        if (it == tokens.end())
        {
            const auto normalized = proof->statement()->normalize()->to_tokens();
            py::tuple immutable_tokens(normalized.size());
            for (size_t i = 0; i < normalized.size(); ++i)
            {
                auto [token, inserted] = token_strings.try_emplace(normalized[i]);
                if (inserted)
                {
                    token->second = py::str(normalized[i]);
                }
                immutable_tokens[i] = token->second;
            }
            it = tokens.emplace(proof, std::move(immutable_tokens)).first;
        }
        if (immutable_tokens)
        {
            return it->second;
        }
        return py::list(it->second);
    };

    py::list graph;
    for (const Proof *proof : solver.checked_statements())
    {
        if (((limit_to_proofs || limit_to_verdicts) && !needed.count(proof)) ||
            (!goal_predicates.empty() && !goal_predicates.count(proof->statement()->name())))
        {
            continue;
        }
        if (!proof->is_proved())
        {
            cout << "?????" << endl;
            continue;
        }
        py::list dependencies;
        for (const Proof *premise : proof->get_dependencies())
        {
            dependencies.append(statement_tokens(premise));
        }
        graph.append(py::make_tuple(statement_tokens(proof), std::move(dependencies), proof->reason()));
    }
    return graph;
}

extern "C"
{
    pair<bool, py::list> run_ddar(
        string name,
        vector<tuple<string, double, double>> points,
        vector<pair<string, vector<string>>> premises,
        vector<pair<string, vector<string>>> goals,
        int max_level,
        py::dict config,
        double timeout_seconds = 0.0)
    {
        // Convert Python dict to C++ map
        map<string, bool> config_map;
        for (auto item : config)
        {
            config_map[item.first.cast<string>()] = item.second.cast<bool>();
        }

        const bool immutable_tokens = config_map["immutable_dependency_tokens"];
        std::unordered_set<std::string> goal_predicates;
        if (config_map["export_goal_predicates_only"])
        {
            for (const auto &goal : goals)
            {
                goal_predicates.insert(goal.first);
            }
        }

        Problem problem;
        problem.load_from_data(name, points, premises, goals);

        DDARSolver solver(&problem, config_map);
        solver.set_deadline(timeout_seconds);
        solver.run(max_level);

        // 简化前后依赖图分析（循环论证检测 + 依赖数分布对比），
        // 仅在 config 里显式打开 "analyze_ar_simplify" 时执行，避免刷屏。
        // const bool do_analyze = true;
        //     config_map.count("analyze_ar_simplify") && config_map.at("analyze_ar_simplify");
        // DepGraph dep_graph_before;
        // if (do_analyze)
        // {
        //     dep_graph_before = solver.dependency_graph();
        // }

        // 求解结束后，对前提过多的 AR 推导尝试简化
        // A successful verdict-only query already has every requested fact.
        if (goal_predicates.empty() || !solver.is_solved())
        {
            solver.simplify_ar();
        }

        py::list dep_graph = export_dependency_graph(
            solver, immutable_tokens, goal_predicates, config_map["export_goal_proofs_only"]);

        // if (do_analyze)
        // {
        //     print_dep_graph(dep_graph_before, "before simplify_ar");
        //     print_dep_graph(dep_graph, "after simplify_ar");
        //     analyze_dep_graph(dep_graph_before, "before simplify_ar");
        //     analyze_dep_graph(dep_graph, "after simplify_ar");
        // }

        return make_pair(solver.is_solved(), dep_graph);
    }

    vector<CustomRule> compile_rule_bank(const vector<string> &text)
    {
        for (const auto &rule : text)
        {
            vector<string> fields;
            size_t start = 0;
            while (true)
            {
                const auto separator = rule.find('|', start);
                fields.push_back(rule.substr(start, separator == string::npos ? separator : separator-start));
                if (separator == string::npos) break;
                start = separator + 1;
            }
            if (fields.size() < 3 || fields.size() > 4 || fields[0].find_first_not_of(" \t\r\n") == string::npos)
                throw invalid_argument("Compiled rules require name|premises|conclusions[|guards]");
            for (size_t field = 1; field < fields.size(); ++field)
            {
                const auto &value = fields[field];
                if (field == 3 && value.find_first_not_of(" \t\r\n") == string::npos)
                    continue;
                size_t first = 0;
                while (true)
                {
                    const auto comma = value.find(',', first);
                    stringstream atom(value.substr(first, comma == string::npos ? comma : comma-first));
                    string predicate, argument;
                    if (!(atom >> predicate >> argument))
                        throw invalid_argument("Compiled rule contains an empty or incomplete predicate");
                    if (comma == string::npos) break;
                    first = comma + 1;
                }
            }
        }
        auto rules = parse_custom_theorems(text);
        if (rules.size() != text.size())
            throw invalid_argument("Compiled rule parsing changed the rule count");
        for (auto &rule : rules)
            rule.prepare_static();
        return rules;
    }

    struct CompiledRuleBank
    {
        const vector<CustomRule> rules;
        explicit CompiledRuleBank(const vector<string> &text) : rules(compile_rule_bank(text)) {}
    };

    // Helper: initialize FastGeom + FastState aligned 1-to-1 with Problem::points()
    static bool init_fast_from_problem(
        const Problem &problem,
        const map<string, bool> &config_map,
        const vector<pair<string, vector<string>>> &premises,
        const vector<pair<string, vector<string>>> &goals,
        fast_ddar::FastGeom &out_g,
        fast_ddar::FastState &out_st,
        vector<uint32_t> &out_goal_ids,
        unordered_map<string, uint8_t> &out_pt_id,
        vector<uint32_t> &out_queue)
    {
        const int n = static_cast<int>(problem.num_points());
        if (n == 0 || n + 1 >= fast_ddar::MAX_PTS || goals.empty()) return false;
        out_pt_id.clear();
        out_pt_id.reserve(n + 2);
        double xs[fast_ddar::MAX_PTS], ys[fast_ddar::MAX_PTS];
        for (int i = 0; i < n; ++i)
        {
            const auto &pt = problem.point(i);
            out_pt_id[pt.name()] = static_cast<uint8_t>(i);
            xs[i] = pt.x();
            ys[i] = pt.y();
        }
        out_g.init(n, xs, ys);
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                if (out_g.is_close(i, j)) return false;

        out_goal_ids.clear();
        for (const auto &[k, args] : goals)
        {
            uint64_t fk = 0;
            if (!fast_ddar::parse_fact_key(k, args, out_pt_id, fk)) return false;
            out_goal_ids.push_back(out_st.intern_fact(fk));
        }
        auto rflag = [&](const char *k) -> bool {
            auto it = config_map.find(k);
            return it == config_map.end() ? true : it->second;
        };
        out_st.flags.r27 = rflag("r27");
        out_st.flags.r34 = rflag("r34");
        out_st.flags.r35 = rflag("r35");
        out_st.flags.r41 = rflag("r41");
        out_st.flags.r52 = rflag("r52");
        out_st.flags.r53 = rflag("r53");
        out_st.flags.r60 = rflag("r60");
        out_st.flags.r61 = rflag("r61");
        out_st.flags.r62 = rflag("r62");
        out_st.flags.r63 = rflag("r63");
        out_st.flags.r105 = rflag("r105");
        out_st.flags.r107 = rflag("r107");
        out_st.flags.r108 = rflag("r108");
        out_st.flags.r109 = rflag("r109");
        out_st.flags.r110 = rflag("r110");
        out_st.flags.r111 = rflag("r111");
        out_st.flags.r112 = rflag("r112");
        out_st.flags.r113 = rflag("r113");
        const bool allow_simtri = out_st.flags.r34 || out_st.flags.r35 || out_st.flags.r52 ||
                                  out_st.flags.r53 || out_st.flags.r60 || out_st.flags.r61 ||
                                  out_st.flags.r62 || out_st.flags.r63;
        const bool allow_contri = true;
        bool allow_circle = false;
        for (const auto &[k, _] : goals)
            if (k == "circle") { allow_circle = true; break; }
        fast_ddar::match_base(out_st, out_g, allow_simtri, allow_contri, allow_circle);
        out_queue.clear();
        for (const auto &[k, args] : premises)
        {
            if (k == "circle" && args.size() >= 3)
            {
                auto it0 = out_pt_id.find(args[0]);
                auto it1 = out_pt_id.find(args[1]);
                if (it0 != out_pt_id.end() && it1 != out_pt_id.end())
                {
                    for (size_t pos = 2; pos < args.size(); ++pos)
                    {
                        auto it2 = out_pt_id.find(args[pos]);
                        if (it2 != out_pt_id.end())
                            out_st.prove_fact(out_st.intern_fact(fast_ddar::k_cong(it0->second, it1->second, it0->second, it2->second)), out_g, out_queue);
                    }
                }
                continue;
            }
            uint64_t fk = 0;
            if (fast_ddar::parse_fact_key(k, args, out_pt_id, fk))
                out_st.prove_fact(out_st.intern_fact(fk), out_g, out_queue);
        }
        return true;
    }

    // Run CustomTheoremMatcher -> FastState schedule matching run_ddar_with_rule_bank phases.
    // Returns true if goals are solved.
    static bool run_fast_custom_phases(
        Problem &problem,
        const map<string, bool> &config_map,
        const vector<pair<string, vector<string>>> &premises,
        const vector<pair<string, vector<string>>> &goals,
        const vector<CustomRule> &custom_rules,
        fast_ddar::FastGeom &g,
        fast_ddar::FastState &st,
        const vector<uint32_t> &goal_ids,
        vector<uint32_t> &queue,
        int max_rounds,
        double timeout_seconds,
        int require_point = -1)
    {
        const bool has_dl = timeout_seconds > 0.0;
        const auto dl = std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(timeout_seconds));
        auto expired = [&]() { return has_dl && std::chrono::steady_clock::now() >= dl; };

        const bool try_builtin = config_map.count("custom_try_builtin_first") && config_map.at("custom_try_builtin_first") &&
                                 !goals.empty() && !custom_rules.empty();
        if (try_builtin)
        {
            if (st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                return true;
            if (expired()) return false;
        }

        if (custom_rules.empty())
            return st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl);

        CustomTheoremMatcher matcher(&problem, config_map, nullptr);
        matcher.set_fast_state(&st, 0);
        if (require_point >= 0) matcher.set_require_point(require_point);
        if (has_dl)
        {
            const double rem = std::chrono::duration<double>(dl - std::chrono::steady_clock::now()).count();
            if (rem <= 0.0) return false;
            matcher.set_deadline(rem);
        }

        const bool combine_anchored = config_map.count("custom_combine_anchored") && config_map.at("custom_combine_anchored");
        const bool skip_full_bank = config_map.count("custom_skip_full_bank") && config_map.at("custom_skip_full_bank");
        const bool try_anchored = config_map.count("custom_try_anchored") && config_map.at("custom_try_anchored");
        constexpr size_t shortlist_size = 512;
        const bool try_shortlist = config_map.count("custom_try_shortlist") && config_map.at("custom_try_shortlist") &&
                                   custom_rules.size() > shortlist_size;
        const bool try_fact_anchored = config_map.count("custom_try_fact_anchored") && config_map.at("custom_try_fact_anchored") &&
                                       !premises.empty();
        const bool had_first_pass = try_builtin || combine_anchored || try_anchored || try_shortlist;

        if (combine_anchored && !expired())
        {
            matcher.set_fast_state(&st, 0);
            matcher.match_rules(custom_rules, goals, false);
            if (!premises.empty() && !expired())
                matcher.match_rules(custom_rules, premises, true);
            if (!expired() && st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                return true;
        }
        if (try_anchored && !combine_anchored && !expired())
        {
            matcher.set_fast_state(&st, 0);
            matcher.match_rules(custom_rules, goals, false);
            if (!expired() && st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                return true;
        }
        bool shortlist_ran = false;
        if (try_shortlist && !expired())
        {
            shortlist_ran = true;
            matcher.set_fast_state(&st, 0);
            matcher.match_rules(std::span(custom_rules).first(shortlist_size), {}, false);
            if (!expired() && st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                return true;
        }
        if (try_fact_anchored && !expired())
        {
            matcher.set_fast_state(&st, 0);
            matcher.match_rules(custom_rules, premises, true);
            if (!expired() && st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                return true;
        }
        if (!skip_full_bank && !expired())
        {
            const size_t total = custom_rules.size();
            size_t offset = shortlist_ran ? shortlist_size : 0;
            if (try_shortlist && offset < total)
            {
                constexpr size_t kWaves[] = {2048, 8192, 24576};
                for (size_t wave_end : kWaves)
                {
                    if (offset < wave_end && wave_end < total && !expired())
                    {
                        matcher.set_fast_state(&st, static_cast<uint32_t>(offset));
                        matcher.match_rules(std::span(custom_rules).subspan(offset, wave_end - offset), {}, false);
                        offset = wave_end;
                        if (!expired() && st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                            return true;
                    }
                }
            }
            if (offset < total && !expired())
            {
                matcher.set_fast_state(&st, static_cast<uint32_t>(offset));
                matcher.match_rules(
                    offset > 0 ? std::span(custom_rules).subspan(offset) : std::span(custom_rules), {}, false);
                if (!expired() && st.run_closure(g, goal_ids, queue, max_rounds, dl, has_dl))
                    return true;
            }
        }
        (void)had_first_pass;
        return st.goals_solved(goal_ids, g);
    }

    pair<bool, py::list> run_ddar_with_rule_bank(
        string name,
        vector<tuple<string, double, double>> points,
        vector<pair<string, vector<string>>> premises,
        vector<pair<string, vector<string>>> goals,
        const vector<CustomRule> &custom_rules,
        int max_level,
        py::dict config,
        double timeout_seconds = 0.0)
    {
        // Convert Python dict to C++ map
        map<string, bool> config_map;
        for (auto item : config)
        {
            config_map[item.first.cast<string>()] = item.second.cast<bool>();
        }

        const bool immutable_tokens = config_map["immutable_dependency_tokens"];
        std::unordered_set<std::string> goal_predicates;
        if (config_map["export_goal_predicates_only"])
        {
            for (const auto &goal : goals)
            {
                goal_predicates.insert(goal.first);
            }
        }

        Problem problem;
        problem.load_from_data(name, points, premises, goals);

        // Two-stage FastKernel path:
        // Stage 1: run FastState + CustomTheoremMatcher (zero Statement/Proof* overhead).
        //   - If unsolved -> return {false, []} immediately!
        //   - If solved & verdict_only -> return {true, []} immediately!
        //   - If solved & trace needed -> Stage 2 replays ONLY the fired custom rules
        //     (typically 0-8 rules instead of 15,000+) in DDARSolver to export exact lossless trace!
        auto cfg_flag = [&](const char *k, bool def_val) -> bool {
            auto it = config_map.find(k);
            return it == config_map.end() ? def_val : it->second;
        };
        bool can_use_fast_stage1 =
            !goals.empty() && !points.empty() &&
            cfg_flag("verdict_only", false) &&
            problem.num_points() + 1 < fast_ddar::MAX_PTS &&
            !cfg_flag("custom_validate_plan", false) &&
            cfg_flag("custom_static_plans", true) &&
            cfg_flag("custom_early_guards", true) &&
            cfg_flag("custom_bitset_plan", true) &&
            cfg_flag("custom_use_cache", true) &&
            !cfg_flag("allow_duplicate_points", false);
        bool has_non_fast_ready = false;
        if (can_use_fast_stage1)
        {
            for (const auto &r : custom_rules)
            {
                if (!r.fast_ready)
                {
                    has_non_fast_ready = true;
                    break;
                }
            }
        }
        if (can_use_fast_stage1)
        {
            fast_ddar::FastGeom fg;
            fast_ddar::FastState fst;
            vector<uint32_t> fgoals, fqueue;
            unordered_map<string, uint8_t> fpt_id;
            if (init_fast_from_problem(problem, config_map, premises, goals, fg, fst, fgoals, fpt_id, fqueue))
            {
                const int max_rounds = std::max(max_level * 4, 16);
                const bool fast_solved = run_fast_custom_phases(
                    problem, config_map, premises, goals, custom_rules,
                    fg, fst, fgoals, fqueue, max_rounds, timeout_seconds, -1);
                if (!fast_solved)
                {
                    if (!has_non_fast_ready)
                        return make_pair(false, py::list());
                    // Check if any non-fast_ready rule (e.g. rare rconst rules) can even match this problem.
                    vector<CustomRule> non_fast_rules;
                    for (const auto &r : custom_rules)
                        if (!r.fast_ready)
                            non_fast_rules.push_back(r);
                    CustomTheoremMatcher nf_probe(&problem, config_map, nullptr);
                    if (timeout_seconds > 0.0)
                        nf_probe.set_deadline(timeout_seconds);
                    nf_probe.match_rules(non_fast_rules);
                    if (std::move(nf_probe).take_theorems().empty())
                        return make_pair(false, py::list());
                    // At least one non-fast_ready rule matched -> fall through to full DDARSolver below.
                }
                else
                {
                    if (config_map["verdict_only"])
                    {
                        return make_pair(true, py::list());
                    }
                    // Stage 2: replay ONLY the fired custom rules in DDARSolver to export lossless trace
                    vector<CustomRule> replay_rules;
                    if (!fst.fired_custom_rules.empty() && !custom_rules.empty())
                    {
                        std::sort(fst.fired_custom_rules.begin(), fst.fired_custom_rules.end());
                        fst.fired_custom_rules.erase(
                            std::unique(fst.fired_custom_rules.begin(), fst.fired_custom_rules.end()),
                            fst.fired_custom_rules.end());
                        replay_rules.reserve(fst.fired_custom_rules.size());
                        for (uint32_t ridx : fst.fired_custom_rules)
                            if (ridx < custom_rules.size())
                                replay_rules.push_back(custom_rules[ridx]);
                    }
                    auto replay_solver = std::make_unique<DDARSolver>(&problem, config_map);
                    replay_solver->set_deadline(timeout_seconds > 0.0 ? std::max(timeout_seconds, 0.5) : 0.0);
                    if (!replay_rules.empty())
                        replay_solver->add_custom_theorems(replay_rules);
                    replay_solver->run(max_level);
                    if (replay_solver->is_solved())
                    {
                        if (goal_predicates.empty())
                            replay_solver->simplify_ar();
                        py::list dep_graph = export_dependency_graph(
                            *replay_solver, immutable_tokens, goal_predicates, config_map["export_goal_proofs_only"]);
                        return make_pair(true, dep_graph);
                    }
                    // If Stage 2 replay did not solve (e.g. restricted builtin disabled in config_map),
                    // fall through transparently to full DDARSolver below.
                }
            }
        }

        auto active_solver = std::make_unique<DDARSolver>(&problem, config_map);
        active_solver->set_deadline(timeout_seconds);
        const bool try_builtin = config_map["custom_try_builtin_first"] &&
                                 !goals.empty() && !custom_rules.empty();
        if (try_builtin)
            active_solver->run(max_level);

        const bool combine_anchored = config_map["custom_combine_anchored"] &&
                                      !goals.empty() && !custom_rules.empty();
        const bool skip_full_bank = config_map["custom_skip_full_bank"];
        if (combine_anchored && (!try_builtin || !active_solver->is_solved()) &&
            !active_solver->deadline_exceeded())
        {
            active_solver->add_custom_theorems(custom_rules, goals);
            if (!premises.empty() && !active_solver->deadline_exceeded())
                active_solver->add_custom_theorems(custom_rules, premises, true);
            if (!active_solver->deadline_exceeded())
                active_solver->run(max_level);
        }

        const bool try_anchored = config_map["custom_try_anchored"] &&
                                  !goals.empty() && !custom_rules.empty();
        if (try_anchored && (!(try_builtin || combine_anchored) || !active_solver->is_solved()) &&
            !active_solver->deadline_exceeded())
        {
            active_solver->add_custom_theorems(custom_rules, goals);
            if (!active_solver->deadline_exceeded())
                active_solver->run(max_level);
        }

        constexpr size_t shortlist_size = 512;
        bool shortlist_ran = false;
        const bool try_shortlist = config_map["custom_try_shortlist"] &&
                                    !goals.empty() && custom_rules.size() > shortlist_size;
        if (try_shortlist &&
            (!(try_builtin || combine_anchored || try_anchored) || !active_solver->is_solved()) &&
            !active_solver->deadline_exceeded())
        {
            shortlist_ran = true;
            active_solver->add_custom_theorems(std::span(custom_rules).first(shortlist_size));
            if (!active_solver->deadline_exceeded())
                active_solver->run(std::min(max_level, 12));
        }

        const bool try_fact_anchored = config_map["custom_try_fact_anchored"] &&
                                       !goals.empty() && !premises.empty() && !custom_rules.empty();
        const bool had_first_pass =
            try_builtin || combine_anchored || try_anchored || try_shortlist;
        if (try_fact_anchored && (!had_first_pass || !active_solver->is_solved()) &&
            !active_solver->deadline_exceeded())
        {
            active_solver->add_custom_theorems(custom_rules, premises, true);
            if (!active_solver->deadline_exceeded())
                active_solver->run(std::min(max_level, 12));
        }

        if (!skip_full_bank &&
            ((!had_first_pass && !try_fact_anchored) || !active_solver->is_solved()) &&
            !active_solver->deadline_exceeded())
        {
            const size_t total = custom_rules.size();
            size_t offset = shortlist_ran ? shortlist_size : 0;
            if (total > 0 && offset < total)
            {
                if (try_shortlist && !goals.empty())
                {
                    constexpr size_t kWaves[] = {2048, 8192, 24576};
                    for (size_t wave_end : kWaves)
                    {
                        if (offset < wave_end && wave_end < total &&
                            !active_solver->is_solved() && !active_solver->deadline_exceeded())
                        {
                            active_solver->add_custom_theorems(
                                std::span(custom_rules).subspan(offset, wave_end - offset));
                            offset = wave_end;
                            if (!active_solver->deadline_exceeded())
                                active_solver->run(max_level);
                        }
                    }
                }
                if (offset < total && (!try_shortlist || goals.empty() || !active_solver->is_solved()) &&
                    !active_solver->deadline_exceeded())
                {
                    active_solver->add_custom_theorems(
                        offset > 0 ? std::span(custom_rules).subspan(offset) : std::span(custom_rules));
                    if (!active_solver->deadline_exceeded())
                        active_solver->run(max_level);
                }
            }
            else if (total == 0 && !active_solver->deadline_exceeded())
            {
                active_solver->run(max_level);
            }
        }
        auto &solver = *active_solver;

        if (config_map["verdict_only"] ||
            (!solver.is_solved() && config_map["skip_unsolved_export"]))
        {
            return make_pair(solver.is_solved(), py::list());
        }

        // 简化前后依赖图分析（循环论证检测 + 依赖数分布对比），
        // 仅在 config 里显式打开 "analyze_ar_simplify" 时执行，避免刷屏。
        // const bool do_analyze =
        //     config_map.count("analyze_ar_simplify") && config_map.at("analyze_ar_simplify");
        // DepGraph dep_graph_before;
        // if (do_analyze)
        // {
        //     dep_graph_before = solver.dependency_graph();
        // }

        // 求解结束后，对前提过多的 AR 推导尝试简化
        // A successful verdict-only query already has every requested fact.
        if (goal_predicates.empty() || !solver.is_solved())
        {
            solver.simplify_ar();
        }

        py::list dep_graph = export_dependency_graph(
            solver, immutable_tokens, goal_predicates, config_map["export_goal_proofs_only"]);

        // if (do_analyze)
        // {
        //     print_dep_graph(dep_graph_before, "before simplify_ar");
        // print_dep_graph(dep_graph, "after simplify_ar");
        //     analyze_dep_graph(dep_graph_before, "before simplify_ar");
        //     analyze_dep_graph(dep_graph, "after simplify_ar");
        // }

        return make_pair(solver.is_solved(), dep_graph);
    }

    pair<bool, py::list> run_ddar_with_custom_theorems(
        string name,
        vector<tuple<string, double, double>> points,
        vector<pair<string, vector<string>>> premises,
        vector<pair<string, vector<string>>> goals,
        vector<string> custom_theorem_strings,
        int max_level, py::dict config,
        double timeout_seconds = 0.0)
    {
        auto rules = parse_custom_theorems(custom_theorem_strings);
        return run_ddar_with_rule_bank(std::move(name), std::move(points), std::move(premises),
                                      std::move(goals), rules, max_level, config, timeout_seconds);
    }

    pair<bool, py::list> run_ddar_with_compiled_theorems(
        string name,
        vector<tuple<string, double, double>> points,
        vector<pair<string, vector<string>>> premises,
        vector<pair<string, vector<string>>> goals,
        const CompiledRuleBank &bank,
        int max_level, py::dict config,
        double timeout_seconds = 0.0)
    {
        return run_ddar_with_rule_bank(std::move(name), std::move(points), std::move(premises),
                                      std::move(goals), bank.rules, max_level, config, timeout_seconds);
    }

    pair<bool, int> run_ddar_multi_branches(
        const vector<tuple<string, double, double>> &base_points,
        const vector<pair<string, vector<string>>> &base_premises,
        const vector<pair<string, vector<string>>> &goals,
        const vector<fast_ddar::MultiBranch> &branches,
        int max_level,
        double timeout_seconds = 0.0)
    {
        py::gil_scoped_release release;
        auto res = fast_ddar::score_multi_branches_proto(
            base_points, base_premises, goals, branches,
            std::max(max_level * 4, 16), timeout_seconds, false, false);
        if (res.status == 1)
            return make_pair(true, res.win_idx < 0 ? 0 : res.win_idx);
        return make_pair(false, res.status == -1 ? -2 : -1);
    }

    tuple<int, int, vector<tuple<int, int, int, int>>, vector<vector<uint64_t>>>
    score_ddar_multi_branches(
        const vector<tuple<string, double, double>> &base_points,
        const vector<pair<string, vector<string>>> &base_premises,
        const vector<pair<string, vector<string>>> &goals,
        const vector<fast_ddar::MultiBranch> &branches,
        int max_level,
        double timeout_seconds = 0.0,
        bool return_keys = false)
    {
        py::gil_scoped_release release;
        auto res = fast_ddar::score_multi_branches_proto(
            base_points, base_premises, goals, branches,
            std::max(max_level * 4, 16), timeout_seconds, true, return_keys);
        return make_tuple(res.status, res.win_idx, std::move(res.scores), std::move(res.delta_keys));
    }

    pair<bool, int> run_ddar_aux_branches(
        const string &name,
        const vector<tuple<string, double, double>> &base_points,
        const vector<pair<string, vector<string>>> &base_premises,
        const vector<pair<string, vector<string>>> &goals,
        const vector<tuple<tuple<string, double, double>, vector<pair<string, vector<string>>>>> &branches,
        const CompiledRuleBank &bank,
        int max_level,
        py::dict config,
        double timeout_seconds = 0.0)
    {
        map<string, bool> config_map;
        for (auto item : config)
        {
            config_map[item.first.cast<string>()] = item.second.cast<bool>();
        }
        const auto &custom_rules = bank.rules;
        const bool try_builtin = config_map["custom_try_builtin_first"] &&
                                 !goals.empty() && !custom_rules.empty();
        const bool combine_anchored = config_map["custom_combine_anchored"] &&
                                      !goals.empty() && !custom_rules.empty();
        const bool skip_full_bank = config_map["custom_skip_full_bank"];
        const bool try_anchored = config_map["custom_try_anchored"] &&
                                  !goals.empty() && !custom_rules.empty();
        constexpr size_t shortlist_size = 512;
        const bool try_shortlist = config_map["custom_try_shortlist"] &&
                                   !goals.empty() && custom_rules.size() > shortlist_size;
        const bool try_fact_anchored = config_map["custom_try_fact_anchored"] &&
                                       !goals.empty() && !custom_rules.empty();
        const bool had_first_pass =
            try_builtin || combine_anchored || try_anchored || try_shortlist;

        py::gil_scoped_release release;
        if (!goals.empty() && !base_points.empty() && base_points.size() + 2 < fast_ddar::MAX_PTS)
        {
            if (custom_rules.empty())
            {
                auto [fast_st, fast_idx] = fast_ddar::run_aux_branches_proto_checked(
                    base_points, base_premises, goals, branches, std::max(max_level * 4, 16), timeout_seconds);
                if (fast_st == 1)
                    return make_pair(true, fast_idx < 0 ? 0 : fast_idx);
                if (fast_st == 0)
                    return make_pair(false, -1);
            }
            else
            {
                Problem base_problem;
                base_problem.load_from_data(name, base_points, base_premises, goals);
                fast_ddar::FastGeom base_g;
                fast_ddar::FastState base_st;
                vector<uint32_t> goal_ids, queue;
                unordered_map<string, uint8_t> pt_id;
                if (init_fast_from_problem(base_problem, config_map, base_premises, goals, base_g, base_st, goal_ids, pt_id, queue))
                {
                    const int max_rounds = std::max(max_level * 4, 16);
                    const double base_timeout = timeout_seconds > 0.0 ? std::max(timeout_seconds * 4.0, 0.25) : 0.0;
                    const bool base_has_dl = base_timeout > 0.0;
                    const auto base_dl = std::chrono::steady_clock::now() +
                        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double>(base_timeout));
                    if (base_st.run_closure(base_g, goal_ids, queue, max_rounds, base_dl, base_has_dl))
                        return make_pair(true, 0);
                    // Also run base custom rules once before branching!
                    if (run_fast_custom_phases(base_problem, config_map, base_premises, goals, custom_rules,
                                               base_g, base_st, goal_ids, queue, max_rounds, base_timeout, -1))
                        return make_pair(true, 0);

                    const int B = static_cast<int>(base_problem.num_points());
                    vector<tuple<string, double, double>> pts = base_points;
                    pts.emplace_back("", 0.0, 0.0);
                    vector<pair<string, vector<string>>> prems;
                    prems.reserve(base_premises.size() + 8);
                    bool all_branches_fast = true;
                    for (size_t idx = 0; idx < branches.size(); ++idx)
                    {
                        const auto &npt = std::get<0>(branches[idx]);
                        const auto &extra = std::get<1>(branches[idx]);
                        pts.back() = npt;
                        prems.assign(base_premises.begin(), base_premises.end());
                        prems.insert(prems.end(), extra.begin(), extra.end());

                        Problem bprob;
                        bprob.load_from_data(name, pts, prems, goals);
                        if (static_cast<int>(bprob.num_points()) != B + 1 ||
                            bprob.point(B).name() != std::get<0>(npt))
                        {
                            all_branches_fast = false;
                            break;
                        }
                        fast_ddar::FastGeom g = base_g;
                        g.add_point(B, std::get<1>(npt), std::get<2>(npt));
                        fast_ddar::FastState st = base_st;
                        fast_ddar::match_incremental(st, g, B);

                        pt_id[std::get<0>(npt)] = static_cast<uint8_t>(B);
                        queue.clear();
                        for (const auto &[k, args] : extra)
                        {
                            if (k == "circle" && args.size() >= 3)
                            {
                                auto it0 = pt_id.find(args[0]);
                                auto it1 = pt_id.find(args[1]);
                                if (it0 != pt_id.end() && it1 != pt_id.end())
                                {
                                    for (size_t pos = 2; pos < args.size(); ++pos)
                                    {
                                        auto it2 = pt_id.find(args[pos]);
                                        if (it2 != pt_id.end())
                                            st.prove_fact(st.intern_fact(fast_ddar::k_cong(it0->second, it1->second, it0->second, it2->second)), g, queue);
                                    }
                                }
                                continue;
                            }
                            uint64_t fk = 0;
                            if (fast_ddar::parse_fact_key(k, args, pt_id, fk))
                                st.prove_fact(st.intern_fact(fk), g, queue);
                        }
                        pt_id.erase(std::get<0>(npt));

                        if (run_fast_custom_phases(bprob, config_map, prems, goals, custom_rules,
                                                   g, st, goal_ids, queue, max_rounds, timeout_seconds, B))
                        {
                            return make_pair(true, static_cast<int>(idx));
                        }
                    }
                    if (all_branches_fast)
                        return make_pair(false, -1);
                }
            }
        }
        BaseMatcherCache base_cache;
        std::optional<BaseSolverSnapshot> base_snap;
        if (branches.size() > 1 && !base_points.empty())
        {
            Problem base_problem;
            {
                ScopedDDARTimer _t(g_ddar_profile.load_ms);
                base_problem.load_from_data(name, base_points, base_premises, goals);
            }
            Matcher base_matcher(&base_problem, config_map, &base_cache);
            DDARSolver base_solver(&base_problem, config_map, std::move(base_matcher).take_theorems());
            const double base_timeout = timeout_seconds > 0.0 ? std::max(timeout_seconds * 4.0, 0.25) : 0.0;
            base_solver.set_deadline(base_timeout);
            base_solver.run(max_level);
            if (!custom_rules.empty() && !base_solver.is_solved() && !base_solver.deadline_exceeded())
            {
                base_solver.add_custom_theorems(custom_rules);
                if (!base_solver.deadline_exceeded())
                    base_solver.run(max_level);
            }
            if (base_solver.is_solved())
            {
                return make_pair(true, 0);
            }
            if (!base_cache.has_base_eqpoints && !base_solver.deadline_exceeded())
            {
                base_snap.emplace(base_solver.capture_snapshot());
            }
        }

        vector<tuple<string, double, double>> pts = base_points;
        pts.emplace_back("", 0.0, 0.0);
        vector<pair<string, vector<string>>> prems;
        prems.reserve(base_premises.size() + 8);

        for (size_t idx = 0; idx < branches.size(); ++idx)
        {
            pts.back() = std::get<0>(branches[idx]);
            prems.assign(base_premises.begin(), base_premises.end());
            const auto &extra = std::get<1>(branches[idx]);
            prems.insert(prems.end(), extra.begin(), extra.end());

            Problem problem;
            {
                ScopedDDARTimer _t(g_ddar_profile.load_ms);
                problem.load_from_data(name, pts, prems, goals);
            }
            const auto &new_pt_tuple = std::get<0>(branches[idx]);
            const bool use_snap = base_snap.has_value() &&
                problem.num_points() == base_points.size() + 1 &&
                problem.point(base_points.size()).name() == std::get<0>(new_pt_tuple);
            std::unique_ptr<DDARSolver> solver_ptr;
            if (use_snap)
            {
                Matcher inc_matcher(&problem, config_map, base_cache);
                solver_ptr = std::make_unique<DDARSolver>(
                    &problem, config_map, *base_snap,
                    std::move(inc_matcher).take_theorems(),
                    base_premises.size());
            }
            else
            {
                solver_ptr = std::make_unique<DDARSolver>(&problem, config_map);
            }
            DDARSolver &solver = *solver_ptr;
            if (use_snap && !custom_rules.empty())
            {
                solver.set_custom_require_point(static_cast<int>(base_points.size()));
            }
            solver.set_deadline(timeout_seconds);

            if (try_builtin)
            {
                if (use_snap)
                    solver.run_from_point(base_points.size(), std::max(max_level, 12));
                else
                    solver.run(max_level);
            }
            if (combine_anchored && (!try_builtin || !solver.is_solved()) &&
                !solver.deadline_exceeded())
            {
                solver.add_custom_theorems(custom_rules, goals);
                if (!prems.empty() && !solver.deadline_exceeded())
                    solver.add_custom_theorems(custom_rules, prems, true);
                if (!solver.deadline_exceeded())
                    solver.run(max_level);
            }
            if (try_anchored && (!(try_builtin || combine_anchored) || !solver.is_solved()) &&
                !solver.deadline_exceeded())
            {
                solver.add_custom_theorems(custom_rules, goals);
                if (!solver.deadline_exceeded())
                    solver.run(max_level);
            }
            bool shortlist_ran = false;
            if (try_shortlist &&
                (!(try_builtin || combine_anchored || try_anchored) || !solver.is_solved()) &&
                !solver.deadline_exceeded())
            {
                shortlist_ran = true;
                solver.add_custom_theorems(std::span(custom_rules).first(shortlist_size));
                if (!solver.deadline_exceeded())
                    solver.run(std::min(max_level, 12));
            }
            if (try_fact_anchored && !prems.empty() &&
                (!had_first_pass || !solver.is_solved()) &&
                !solver.deadline_exceeded())
            {
                solver.add_custom_theorems(custom_rules, prems, true);
                if (!solver.deadline_exceeded())
                    solver.run(std::min(max_level, 12));
            }
            if (!skip_full_bank &&
                ((!had_first_pass && !try_fact_anchored) || !solver.is_solved()) &&
                !solver.deadline_exceeded())
            {
                if (!custom_rules.empty())
                {
                    solver.add_custom_theorems(
                        shortlist_ran ? std::span(custom_rules).subspan(shortlist_size) : custom_rules);
                    if (!solver.deadline_exceeded())
                        solver.run(max_level);
                }
                else if (!solver.deadline_exceeded())
                {
                    if (use_snap)
                        solver.run_from_point(base_points.size(), std::max(max_level, 12));
                    else
                        solver.run(max_level);
                }
            }
            if (solver.is_solved())
            {
                return make_pair(true, static_cast<int>(idx));
            }
        }
        return make_pair(false, -1);
    }

    vector<string> get_possible_goals(
        string name,
        vector<tuple<string, double, double>> points,
        vector<pair<string, vector<string>>> premises,
        py::dict config)
    {
        // Convert Python dict to C++ map
        map<string, bool> config_map;
        for (auto item : config)
        {
            config_map[item.first.cast<string>()] = item.second.cast<bool>();
        }

        Problem problem;
        problem.load_from_data(name, points, premises, {});

        DDARSolver solver(&problem, config_map);
        solver.run(500);

        vector<string> possible_goals;

        for (const auto &app : solver.applications())
        {
            if (app.state() != ApplicationState::PENDING)
            {
                continue;
            }
            for (const auto &c : app.conclusions())
            {
                if (c->statement()->name() == "secant" || c->is_proved())
                {
                    continue;
                }
                possible_goals.push_back(c->statement()->to_string());
            }
        }
        std::sort(possible_goals.begin(), possible_goals.end());
        auto it = std::unique(possible_goals.begin(), possible_goals.end());
        possible_goals.erase(it, possible_goals.end());
        return possible_goals;
    }

    pair<vector<int>, vector<ApplicationInfo>> check_goals(
        string name,
        vector<tuple<string, double, double>> points,
        vector<pair<string, vector<string>>> premises,
        vector<pair<string, vector<string>>> goals,
        int max_level,
        py::dict config,
        bool need_applications = false)
    {
        // Convert Python dict to C++ map
        map<string, bool> config_map;
        for (auto item : config)
        {
            config_map[item.first.cast<string>()] = item.second.cast<bool>();
        }

        Problem problem;
        problem.load_from_data(name, points, premises, goals);
        DDARSolver solver(&problem, config_map);
        solver.run(max_level);

        vector<int> solved_indices;
        const auto &solver_goals = solver.goals();
        for (size_t i = 0; i < solver_goals.size(); ++i)
        {
            if (solver_goals[i]->is_proved())
            {
                solved_indices.push_back(static_cast<int>(i));
            }
        }

        vector<ApplicationInfo> pending_apps;
        if (need_applications)
        {
            for (const auto &app : solver.applications())
            {
                if (app.state() != ApplicationState::PENDING)
                {
                    continue;
                }

                ApplicationInfo info;
                vector<size_t> proved_indices;

                // 收集前提和已证明的前提索引
                for (size_t i = 0; i < app.hypotheses().size(); ++i)
                {
                    const auto *hyp = app.hypotheses()[i];
                    info.premises.push_back(hyp->statement()->to_string());
                    if (hyp->is_proved())
                    {
                        proved_indices.push_back(i);
                    }
                }

                // 收集结论
                for (const auto *conc : app.conclusions())
                {
                    info.conclusions.push_back(conc->statement()->to_string());
                }

                info.proved_premises = proved_indices;
                pending_apps.push_back(info);
            }
        }

        return make_pair(solved_indices, pending_apps);
    }
}

PYBIND11_MODULE(DDAR, m)
{
    m.def("check_numerical_statements", [](
        const vector<tuple<string,double,double>> &points,
        const vector<pair<string,vector<string>>> &statements) {
        vector<bool> result(statements.size(),false);
        Problem problem;
        unordered_set<string> names;
        for (const auto &point : points) {
            if (!std::isfinite(get<1>(point)) || !std::isfinite(get<2>(point)) ||
                !names.insert(get<0>(point)).second)
                return result;
            problem.add_point(get<0>(point),get<1>(point),get<2>(point));
        }
        for (size_t i=0;i<statements.size();++i) {
            try {
                const auto &kind=statements[i].first;
                const auto &args=statements[i].second;
                if (kind=="diff") {
                    if (args.size() == 2) {
                        const auto &a = problem.find_point(args[0]);
                        const auto &b = problem.find_point(args[1]);
                        result[i] = std::isfinite(std::hypot(a.x() - b.x(), a.y() - b.y())) &&
                                    !a.is_close(b);
                    }
                } else if (kind=="angle_defined" || kind=="neqangle") {
                    auto statement=problem.create_statement("eqangle",args);
                    result[i]=statement && statement->check_nondegen() &&
                        (kind=="angle_defined" || !statement->check_equations());
                } else if (kind=="ncyclic") {
                    if (args.size() == 4) {
                        result[i] = eval_ncyclic_guard(
                            problem.find_point(args[0]),
                            problem.find_point(args[1]),
                            problem.find_point(args[2]),
                            problem.find_point(args[3]));
                    }
                } else {
                    auto statement=problem.create_statement(kind,args);
                    result[i]=statement && statement->check_numerically();
                }
            } catch (const std::exception &) {
                result[i]=false;
            }
        }
        return result;
    }, py::arg("points"), py::arg("statements"), py::call_guard<py::gil_scoped_release>());
#ifdef DDAR_PGO_BUILD
    m.attr("build_variant") = "pgo";
#else
    m.attr("build_variant") = "release";
#endif
    py::class_<ApplicationInfo>(m, "ApplicationInfo")
        .def(py::init<>())
        .def_readwrite("premises", &ApplicationInfo::premises)
        .def_readwrite("conclusions", &ApplicationInfo::conclusions)
        .def_readwrite("proved_premises", &ApplicationInfo::proved_premises);

    m.def("set_profile", [](bool enabled) {
        g_ddar_profile.enabled = enabled;
        if (enabled) g_ddar_profile.reset();
    }, py::arg("enabled"));
    m.def("get_profile", []() { return g_ddar_profile.to_map(); });
    m.def("run_ddar", &run_ddar, "Run DDAR with given problem",
          py::arg("name"),
          py::arg("points"),
          py::arg("premises"),
          py::arg("goals"),
          py::arg("max_level"),
          py::arg("config"),
          py::arg("timeout_seconds") = 0.0);

    py::class_<CompiledRuleBank>(m, "CompiledRuleBank")
        .def(py::init<const vector<string> &>())
        .def("__len__", [](const CompiledRuleBank &bank) { return bank.rules.size(); });
    m.def("compile_custom_theorems", [](const vector<string> &rules) { return std::make_unique<CompiledRuleBank>(rules); },
          py::arg("rules"), "Compile an immutable rule bank once for repeated problems");
    m.def("run_ddar_with_compiled_theorems", &run_ddar_with_compiled_theorems,
          py::arg("name"), py::arg("points"), py::arg("premises"), py::arg("goals"),
          py::arg("bank"), py::arg("max_level"), py::arg("config"),
          py::arg("timeout_seconds") = 0.0);
    m.def("run_ddar_aux_branches", &run_ddar_aux_branches,
          py::arg("name"), py::arg("base_points"), py::arg("base_premises"), py::arg("goals"),
          py::arg("branches"), py::arg("bank"), py::arg("max_level"), py::arg("config"),
          py::arg("timeout_seconds") = 0.0);
    m.def("run_ddar_multi_branches", &run_ddar_multi_branches,
          py::arg("base_points"), py::arg("base_premises"), py::arg("goals"),
          py::arg("branches"), py::arg("max_level"), py::arg("timeout_seconds") = 0.0);
    m.def("score_ddar_multi_branches", &score_ddar_multi_branches,
          py::arg("base_points"), py::arg("base_premises"), py::arg("goals"),
          py::arg("branches"), py::arg("max_level"),
          py::arg("timeout_seconds") = 0.0, py::arg("return_keys") = false);

    m.def("run_ddar_with_custom_theorems", &run_ddar_with_custom_theorems,
          "Run DDAR with custom theorems",
          py::arg("name"),
          py::arg("points"),
          py::arg("premises"),
          py::arg("goals"),
          py::arg("custom_theorem_strings"),
          py::arg("max_level"),
          py::arg("config"),
          py::arg("timeout_seconds") = 0.0);

    m.def("get_possible_goals", &get_possible_goals,
          "Get all possible goals for a given problem",
          py::arg("name"),
          py::arg("points"),
          py::arg("premises"),
          py::arg("config"));

    m.def("check_goals", &check_goals,
          "Check which goals are solved and return their indices",
          py::arg("name"),
          py::arg("points"),
          py::arg("premises"),
          py::arg("goals"),
          py::arg("max_level"),
          py::arg("config"),
          py::arg("need_applications") = false);

    m.def("pack_short_fact_key", &pack_short_fact_key,
          py::arg("pred_id"), py::arg("sym_code"), py::arg("pts"));

    py::class_<ShortTargetOptions>(m, "ShortTargetOptions")
        .def(py::init<int, int>(), py::arg("num_shapes"), py::arg("num_points"))
        .def("set_shape_variants", &ShortTargetOptions::set_shape_variants,
             py::arg("shape_id"), py::arg("arity"), py::arg("variants"), py::arg("distinct_count"))
        .def("add_shape_variants", &ShortTargetOptions::add_shape_variants,
             py::arg("shape_id"), py::arg("arity"), py::arg("new_variants"), py::arg("new_distinct_count"))
        .def("set_known_keys", &ShortTargetOptions::set_known_keys, py::arg("keys"))
        .def("add_known_key", &ShortTargetOptions::add_known_key, py::arg("key"))
        .def("has_known_key", &ShortTargetOptions::has_known_key, py::arg("key"));

    py::class_<ShortRuleIndex>(m, "ShortRuleIndex")
        .def(py::init<int, vector<uint8_t>>(), py::arg("num_shapes"), py::arg("is_premise_shape"))
        .def("__len__", &ShortRuleIndex::size)
        .def("add_rule", &ShortRuleIndex::add_rule,
             py::arg("rank"), py::arg("point_count"), py::arg("num_vars"),
             py::arg("body_counts"), py::arg("body_lits"), py::arg("head_lits"), py::arg("conclusions"))
        .def("finalize", &ShortRuleIndex::finalize)
        .def("select_body_candidates", &ShortRuleIndex::select_body_candidates,
             py::arg("opts"), py::arg("target_rank"), py::arg("excluded_ranks"), py::arg("candidate_limit"))
        .def("run_body_candidates", &ShortRuleIndex::run_body_candidates,
             py::arg("opts"), py::arg("candidates"), py::arg("start_idx"), py::arg("options_changed"),
             py::arg("failed_at"), py::arg("changed_at"), py::arg("match_budget"))
        .def("find_head_matches", &ShortRuleIndex::find_head_matches,
             py::arg("opts"), py::arg("head_shape_id"), py::arg("target_rank"),
             py::arg("excluded_ranks"), py::arg("start_pos"), py::arg("candidate_limit"),
             py::arg("match_budget"), py::arg("max_results") = 8);

    py::class_<FastResidualSystem>(m, "FastResidualSystem")
        .def(py::init<const std::vector<std::pair<std::string, std::vector<int>>> &, int>(),
             py::arg("specs"), py::arg("n_pts"))
        .def_property_readonly("empty", &FastResidualSystem::empty)
        .def_property_readonly("num_rows", &FastResidualSystem::num_rows)
        .def("eval_batch", &FastResidualSystem::eval_batch, py::arg("x_batch"))
        .def("jacobian", &FastResidualSystem::jacobian, py::arg("x"), py::arg("fd_step") = 1e-6)
        .def("gauss_newton_trials", &FastResidualSystem::gauss_newton_trials,
             py::arg("x0"), py::arg("directions"), py::arg("goal_sys"),
             py::arg("gn_steps") = 5, py::arg("zero_tol") = 1e-10, py::arg("goal_tol") = 1e-3)
        .def("search_counterexample_trials", &FastResidualSystem::search_counterexample_trials,
             py::arg("x0"), py::arg("jac_ret"), py::arg("jac_goal"), py::arg("goal_sys"),
             py::arg("gauge_basis"), py::arg("nonlinear_directions") = 0, py::arg("skip_linear") = false,
             py::arg("gn_steps") = 5, py::arg("zero_tol") = 1e-10, py::arg("goal_tol") = 1e-3);

    m.def("find_renamed_covered_indices", &find_renamed_covered_indices,
          py::call_guard<py::gil_scoped_release>(),
          py::arg("num_shapes"), py::arg("perms_by_shape"), py::arg("rules"),
          py::arg("candidate_limit") = 128, py::arg("match_budget") = 2048);

    m.def("run_fast_ddar_proto", &fast_ddar::run_aux_branches_proto,
          py::call_guard<py::gil_scoped_release>(),
          py::arg("base_points"), py::arg("base_premises"), py::arg("goals"),
          py::arg("branches"), py::arg("max_rounds") = 32, py::arg("timeout_seconds") = 0.0);
}
