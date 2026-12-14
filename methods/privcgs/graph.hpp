#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using I = std::int64_t;
using Key = std::uint64_t;
using Rng = std::mt19937_64;

class Weights {
    std::vector<double> value_, tree_;
public:
    explicit Weights(std::vector<double> value)
        : value_(std::move(value)), tree_(value_.size() + 1, 0.) {
        for (int i = 1; i < int(tree_.size()); ++i) {
            tree_[i] += value_[i-1];
            int parent = i + (i & -i);
            if (parent < int(tree_.size())) tree_[parent] += tree_[i];
        }
    }
    void set(int index, double value) {
        double change = value - value_[index];
        value_[index] = value;
        for (int i = index + 1; i < int(tree_.size()); i += i & -i) tree_[i] += change;
    }
    int sample(Rng& rng) const {
        int n = int(value_.size());
        double total = 0.;
        for (int i = n; i; i -= i & -i) total += tree_[i];
        if (!(total > 0.)) return -1;
        double goal = std::generate_canonical<double, 53>(rng) * total;
        int index = 0, step = 1;
        while (step <= n / 2) step *= 2;
        for (; step > 0; step /= 2) {
            int next = index + step;
            if (next <= n && tree_[next] <= goal) {
                goal -= tree_[next];
                index = next;
            }
        }
        return index < n && value_[index] > 0. ? index : -1;
    }
};

struct Positions { int lower, upper; };

class Graph {
    const int n_;
    std::vector<std::vector<int>> neighbors_;
    std::unordered_map<Key, Positions> edges_;
public:
    Graph(int n, I m) : n_(n), neighbors_(n) { edges_.reserve(m); }
    Key key(int u, int v) const {
        return Key(std::min(u, v)) * n_ + std::max(u, v);
    }
    int degree(int v) const { return int(neighbors_[v].size()); }
    bool legal(int u, int v) const {
        return v >= 0 && u != v && !edges_.count(key(u,v));
    }
    void add(int u, int v) {
        if (u > v) std::swap(u,v);
        auto inserted = edges_.emplace(key(u,v), Positions{degree(u),degree(v)});
        if (!inserted.second || u == v) throw std::logic_error("non-simple insertion");
        neighbors_[u].push_back(v);
        neighbors_[v].push_back(u);
    }
    void remove(int u, int v) {
        if (u > v) std::swap(u,v);
        auto found = edges_.find(key(u,v));
        if (found == edges_.end()) throw std::logic_error("missing removal");
        Positions index = found->second;
        edges_.erase(found);
        remove_neighbor(u, index.lower);
        remove_neighbor(v, index.upper);
    }
    int neighbor(int u, Rng& rng) const {
        return neighbors_[u][std::uniform_int_distribution<int>(0, degree(u)-1)(rng)];
    }
    void save(I* dest) const {
        std::vector<Key> sorted;
        sorted.reserve(edges_.size());
        for (const auto& edge : edges_) sorted.push_back(edge.first);
        std::sort(sorted.begin(), sorted.end());
        for (Key edge : sorted) {
            *dest++ = edge / n_;
            *dest++ = edge % n_;
        }
    }
private:
    void remove_neighbor(int u, int index) {
        auto& row = neighbors_[u];
        int replacement = row.back();
        if (index < int(row.size()) - 1) {
            row[index] = replacement;
            auto& position = edges_.at(key(u, replacement));
            (u < replacement ? position.lower : position.upper) = index;
        }
        row.pop_back();
    }
};
