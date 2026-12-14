// Sparse Gibbs updates and block-constrained synthesis.
#include "graph.hpp"

#include <array>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>

#ifdef _WIN32
#define OHB extern "C" __declspec(dllexport)
#else
#define OHB extern "C"
#endif

static I slot(int a, int b, int k) {
    if (a > b) std::swap(a, b);
    return I(a) * k - I(a) * (I(a) + 1) / 2 + b;
}

OHB int ohb_gibbs_sweep(int n, const I* offsets, const I* neighbors, const double* deg,
                         std::int8_t* spins, const I* order, const double* uniforms,
                         double eta, double null_scale, int block_size) {
    if (n < 1 || block_size < 1) return 1;
    try {
        double signed_volume = 0.;
        for (int v = 0; v < n; ++v) signed_volume += deg[v] * spins[v];
        std::vector<std::int8_t> next(std::min(block_size, n));
        for (int first = 0; first < n;) {
            int len = std::min(block_size, n - first);
            for (int j = 0; j < len; ++j) {
                int v = int(order[first + j]);
                I field = 0;
                for (I edge = offsets[v]; edge < offsets[v + 1]; ++edge) field += spins[neighbors[edge]];
                double logit = eta * (double(field) - null_scale * deg[v] *
                                      (signed_volume - deg[v] * spins[v]));
                double exp_safe = std::exp(-std::abs(logit));
                double probability = logit >= 0 ? 1. / (1. + exp_safe) : exp_safe / (1. + exp_safe);
                next[j] = uniforms[first + j] < probability ? 1 : -1;
            }
            for (int j = 0; j < len; ++j) {
                int v = int(order[first + j]);
                signed_volume += deg[v] * (next[j] - spins[v]);
                spins[v] = next[j];
            }
            first += len;
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "OHB Gibbs: %s\n", error.what());
        return 2;
    }
}

class Forest {
    std::vector<int> parent, size;
public:
    explicit Forest(int n) : parent(n), size(n, 1) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int u) {
        while (parent[u] != u) { parent[u] = parent[parent[u]]; u = parent[u]; }
        return u;
    }
    int count(int u) { return size[find(u)]; }
    bool join(int u, int v) {
        u = find(u); v = find(v);
        if (u == v) return false;
        if (size[u] < size[v]) std::swap(u, v);
        parent[v] = u; size[u] += size[v];
        return true;
    }
};

OHB int ohb_merge_components(int n, int k, I m, int size_limit, const I* labels,
                             const double* observed, I* edges, I* report) {
    try {
        Forest forest(n);
        std::vector<unsigned char> redundant(m);
        std::vector<double> residual(observed, observed + I(k) * (I(k) + 1) / 2);
        auto block = [&](int u, int v) { return slot(int(labels[u]), int(labels[v]), k); };
        for (I e = 0; e < m; ++e) {
            int a = int(edges[2 * e]), b = int(edges[2 * e + 1]);
            redundant[e] = !forest.join(a, b);
            --residual[block(a, b)];
        }
        int largest = 0;
        for (int v = 1; v < n; ++v) if (forest.count(v) > forest.count(largest)) largest = v;
        int root = forest.find(largest);
        report[0] = forest.count(root);
        std::vector<I> first_edge(n, -1), donors;
        for (I e = 0; e < m; ++e) {
            int part = forest.find(int(edges[2 * e]));
            if (part == root && redundant[e]) donors.push_back(e);
            if (part != root && first_edge[part] < 0 && forest.count(part) <= size_limit) first_edge[part] = e;
        }
        std::stable_partition(donors.begin(), donors.end(), [&](I e) {
            return labels[edges[2 * e]] != labels[edges[2 * e + 1]];
        });
        I merged = 0, eligible = 0, donor_cursor = 0;
        for (int component = 0; component < n; ++component) {
            I e = first_edge[component];
            if (e < 0) continue;
            ++eligible;
            if (donor_cursor >= I(donors.size())) continue;
            I f = donors[donor_cursor++];
            int a = int(edges[2 * e]), b = int(edges[2 * e + 1]);
            int u = int(edges[2 * f]), v = int(edges[2 * f + 1]);
            auto changes = [&](int c, int d) {
                return std::array<I, 4>{block(a, b), block(u, v), block(a, c), block(b, d)};
            };
            auto gain = [&](const std::array<I, 4>& ids) {
                double value = 0.;
                for (int i = 0; i < 4; ++i) {
                    int t = i < 2 ? -1 : 1;
                    double prior = residual[ids[i]];
                    for (int j = 0; j < i; ++j) if (ids[j] == ids[i]) prior -= j < 2 ? -1 : 1;
                    value += t * prior - .5;
                }
                return value;
            };
            if (gain(changes(v, u)) > gain(changes(u, v))) std::swap(u, v);
            const auto ids = changes(u, v);
            if (gain(ids)<0.) continue;
            ++merged;
            for (int i = 0; i < 4; ++i) residual[ids[i]] -= i < 2 ? -1 : 1;
            edges[2 * e] = std::min(a, u); edges[2 * e + 1] = std::max(a, u);
            edges[2 * f] = std::min(b, v); edges[2 * f + 1] = std::max(b, v);
            forest.join(root, component);
        }
        report[1] = forest.count(root); report[2] = eligible; report[3] = merged;
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "OHB component merge: %s\n", error.what());
        return 1;
    }
}

namespace direct {
using Edge = std::pair<int, int>;
using Key = std::uint64_t;

Key key(int a, int b) {
    if (a > b) std::swap(a, b);
    return (Key(a) << 32) | Key(b);
}

class FlatEdgeSet {
    std::vector<Key> table;
    std::size_t mask;

    static std::size_t mixed(Key x) {
        x ^= x >> 30;
        x *= UINT64_C(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x *= UINT64_C(0x94d049bb133111eb);
        return x ^ (x >> 31);
    }

    std::size_t find(Key x) const {
        std::size_t p = mixed(x) & mask;
        while (table[p] && table[p] != x) p = (p + 1) & mask;
        return p;
    }

public:
    explicit FlatEdgeSet(std::size_t m) {
        std::size_t capacity = 8;
        while (capacity < m * 2 + (m + 1) / 2) capacity *= 2;
        table.resize(capacity);
        mask = capacity - 1;
    }

    bool has(int a, int b) const {
        const Key x = key(a, b);
        return x && table[find(x)] == x;
    }

    void add(int a, int b) {
        const Key x = key(a, b);
        const std::size_t p = find(x);
        if (!x || a == b || table[p]) throw std::logic_error("invalid FlatEdgeSet insertion");
        table[p] = x;
    }

    void erase(int a, int b) {
        std::size_t hole = find(key(a, b));
        if (!table[hole]) throw std::logic_error("missing FlatEdgeSet edge");
        for (std::size_t p = (hole + 1) & mask; table[p]; p = (p + 1) & mask) {
            const std::size_t origin = mixed(table[p]) & mask;
            if (((hole - origin) & mask) < ((p - origin) & mask)) {
                table[hole] = table[p];
                hole = p;
            }
        }
        table[hole] = 0;
    }
};

struct BlockState {
    const I* labels;
    const double* q;
    int k;
    std::vector<I> counts;
    BlockState(const I* labels, const double* q, int k)
        : labels(labels), q(q), k(k), counts(I(k) * (I(k) + 1) / 2) {}

    I block(int u, int v) const { return slot(labels[u], labels[v], k); }

    template<std::size_t N>
    double gain(const std::array<I, N>& ids, std::size_t removed) const {
        double gained = 0.;
        for (std::size_t i = 0; i < N; ++i) {
            const int delta = i < removed ? -1 : 1;
            double residual = q[ids[i]] - counts[ids[i]];
            for (std::size_t j = 0; j < i; ++j)
                if (ids[j] == ids[i]) residual -= j < removed ? -1 : 1;
            gained += delta * residual - .5;
        }
        return gained;
    }

    template<std::size_t N>
    void apply(const std::array<I, N>& ids, std::size_t removed) {
        for (std::size_t i = 0; i < N; ++i) counts[ids[i]] += i < removed ? -1 : 1;
    }
};

void save(std::vector<Edge>& edges, I* out) {
    for (auto& [a,b] : edges) if (a > b) std::swap(a,b);
    std::sort(edges.begin(), edges.end());
    for (auto [a,b] : edges) { *out++ = a; *out++ = b; }
}

struct Realization {
    const I* target;
    const I* quotas;
    BlockState blocks;
    FlatEdgeSet index;
    std::vector<Edge> edges;
    std::vector<int> rem;
    Rng rng;

    Realization(int n, int k, I m, const I* labels, const I* degrees,
                const I* projected, const double* q, Key seed)
        : target(degrees), quotas(projected), blocks(labels, q, k), index(m),
          rem(n), rng(seed) {
        edges.reserve(m);
        for (int v = 0; v < n; ++v) {
            if (labels[v] < 0 || labels[v] >= k || target[v] < 0 || target[v] >= n)
                throw std::invalid_argument("invalid direct degree or label");
            rem[v] = int(target[v]);
        }
    }

    bool legal(int a, int b) const {
        return a != b && !(target[a] == 1 && target[b] == 1) && !index.has(a, b);
    }
    void add(int a, int b) {
        if (rem[a] < 1 || rem[b] < 1) throw std::logic_error("stub oversubscription");
        --rem[a];
        --rem[b];
        index.add(a, b);
        ++blocks.counts[blocks.block(a,b)];
        edges.emplace_back(a,b);
    }

    void pair_stubs(std::vector<int>& left, std::vector<int>& right, bool same) {
        for (int round = 0; round < 3; ++round) {
            if (left.size() < (same ? 2 : 1) || (!same && right.empty())) break;
            std::shuffle(left.begin(), left.end(), rng);
            if (!same) std::shuffle(right.begin(), right.end(), rng);
            const std::size_t pairs = same ? left.size()/2 : std::min(left.size(), right.size());
            std::size_t nl = 0, nr = 0;
            for (std::size_t i = 0; i < pairs; ++i) {
                const int u = left[same ? 2*i : i];
                const int v = same ? left[2*i+1] : right[i];
                if (legal(u,v)) add(u,v);
                else {
                    left[nl++] = u;
                    if (same) left[nl++] = v;
                    else right[nr++] = v;
                }
            }
            const std::size_t last = same ? 2*pairs : pairs;
            for (std::size_t i = last; i < left.size(); ++i) left[nl++] = left[i];
            if (!same) {
                for (std::size_t i = pairs; i < right.size(); ++i) right[nr++] = right[i];
                right.resize(nr);
            }
            left.resize(nl);
        }
    }

    // A successor set whose exhausted entries can never become active again.
    struct ActivePositions {
        std::vector<int> next;
        explicit ActivePositions(std::size_t size) : next(size+1) {
            std::iota(next.begin(),next.end(),0);
        }
        int find(int i) {
            int root=i;
            while (next[root]!=root) root=next[root];
            while (next[i]!=i) {
                const int parent=next[i];
                next[i]=root;
                i=parent;
            }
            return root;
        }
        void erase(int i) { next[i]=find(i+1); }
    };

    I global_packed=0, intra_packed=0;

    I remaining_quota(int a, int b) const {
        const I id=slot(a,b,blocks.k);
        return quotas[id]-blocks.counts[id];
    }

    void check_block_volume() const {
        const int k=blocks.k;
        std::vector<I> volumes(k);
        for (std::size_t u=0;u<rem.size();++u) volumes[blocks.labels[u]]+=rem[u];
        for (int a=0;a<k;++a) {
            I row=0;
            for (int b=0;b<k;++b) {
                const I quota=remaining_quota(a,b);
                if (quota<0) throw std::logic_error("packing exceeded a projected block quota");
                row+=(a==b ? 2 : 1)*quota;
            }
            if (row!=volumes[a]) throw std::logic_error("residual block-volume invariant violated");
        }
    }

    void pack_global_static(double fraction) {
        const int k=blocks.k, reserve=int(std::lround(2.0*(1.0-fraction)));
        std::vector<int> order;
        for (int u=0;u<int(rem.size());++u) if (rem[u]) order.push_back(u);
        std::shuffle(order.begin(),order.end(),rng);
        std::stable_sort(order.begin(),order.end(),[&](int u,int v){return target[u]>target[v];});
        std::vector<std::vector<int>> by_block(k);
        for (int rank=0;rank<int(order.size());++rank)
            by_block[blocks.labels[order[rank]]].push_back(rank);

        std::vector<ActivePositions> active;
        active.reserve(k);
        for (const auto& block:by_block) active.emplace_back(block.size());
        std::vector<int> head(k), cursor(k);
        using Entry=std::pair<int,int>;
        for (int rank=0;rank<int(order.size());++rank) {
            const int u=order[rank], a=blocks.labels[u];
            const int packable=std::max(0,rem[u]-reserve);
            int budget=fraction==1. ? packable : int(std::lround(fraction*packable));
            if (!budget) continue;
            std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> pending;
            auto offer=[&](int b) {
                if (!remaining_quota(a,b)) return;
                auto& set=active[b];
                const auto& block=by_block[b];
                int j=set.find(cursor[b]);
                while (j<int(block.size()) && (block[j]<=rank || rem[order[block[j]]]<=reserve)) {
                    set.erase(j);
                    j=set.find(j);
                }
                cursor[b]=j;
                if (j<int(block.size())) pending.emplace(block[j],b);
            };
            for (int b=0;b<k;++b) {
                cursor[b]=head[b];
                offer(b);
                head[b]=cursor[b];
            }
            while (budget && rem[u] && !pending.empty()) {
                const auto [r,b]=pending.top();
                pending.pop();
                const int v=order[r];
                if (rem[v]>reserve && legal(u,v)) {
                    add(u,v);
                    if (rem[v]<=reserve) active[b].erase(cursor[b]);
                    --budget;
                    ++global_packed;
                }
                ++cursor[b];
                if (budget && rem[u]) offer(b);
            }
        }
    }

    void pack_intra_static(std::vector<int>& bag, const std::vector<int>& vertices,
                           std::vector<int>& rank, double fraction) {
        const int size=int(vertices.size());
        for (int i=0;i<size;++i) rank[vertices[i]]=i;
        std::vector<int> local(size);
        for (int u:bag) ++local[rank[u]];
        ActivePositions active(size);
        const int reserve=2;
        for (int i=0;i<size;++i) {
            const int packable=std::max(0,local[i]-reserve);
            int budget=fraction==1. ? packable : int(std::lround(fraction*packable));
            for (int j=active.find(i+1);budget && local[i] && j<size;j=active.find(j+1)) {
                if (local[j]<=reserve) {
                    active.erase(j);
                    continue;
                }
                const int u=vertices[i],v=vertices[j];
                if (!legal(u,v)) continue;
                add(u,v);
                --local[i];
                if (--local[j]<=reserve) active.erase(j);
                --budget;
                ++intra_packed;
            }
        }
        bag.clear();
        for (int i=0;i<size;++i) bag.insert(bag.end(),local[i],vertices[i]);
    }

    void pair_intra(std::vector<int>& bag, const std::vector<int>& vertices,
                    std::vector<int>& rank, double beta, double alpha, double p_intra) {
        if (p_intra>0. && !bag.empty()) pack_intra_static(bag,vertices,rank,p_intra);
        const int size = int(vertices.size());
        if (beta == 0. || size <= 12 || bag.empty()) {
            pair_stubs(bag,bag,true);
            return;
        }
        // Interpolate from a uniform shuffle to target-degree order and
        // use the same alpha for the log-scale bucket widths.
        std::vector<int> mixed(vertices);
        std::shuffle(mixed.begin(),mixed.end(),rng);
        const double fraction=std::clamp(alpha, 0., 1.);
        if (fraction==1.) {
            mixed=vertices;
        } else if (fraction>0.) {
            for (int i=0;i<size;++i)rank[mixed[i]]=i;
            std::vector<std::pair<double,int>> order(size);
            for(int i=0;i<size;++i) {
                const int u=vertices[i];
                order[i]={fraction*i+(1.-fraction)*rank[u],u};
            }
            std::sort(order.begin(),order.end());
            for(int i=0;i<size;++i)mixed[i]=order[i].second;
        }
        for(int i=0;i<size;++i)rank[mixed[i]]=i;
        const double uniform_width=std::max(12.,std::pow(double(size),1.-.85*beta));
        std::vector<int> boundaries{0}, shifted{0};
        for(int first=0; first<size;) {
            const double degree_width=std::max(12.,1.25*std::pow(double(target[mixed[first]]),.85));
            const int width=std::max(12,int(std::lround(std::exp(
                (1.-fraction)*std::log(uniform_width)+fraction*std::log(degree_width)))));
            const int end = first+std::min(width,size-first);
            const int mid = first+(end-first)/2;
            if(mid>shifted.back())shifted.push_back(mid);
            boundaries.push_back(end);
            first=end;
        }
        if(shifted.back()!=size)shifted.push_back(size);
        const auto num_a=boundaries.size()-1;
        std::vector<std::vector<int>> local(num_a+shifted.size()-1);
        std::vector<int> pooled;
        pooled.reserve(bag.size());
        for(std::size_t first=0; first<bag.size();){
            const int u=bag[first], position=rank[u];
            std::size_t last=first+1;
            while(last<bag.size() && bag[last]==u)++last;
            const int stubs=int(last-first);
            const auto a=std::upper_bound(boundaries.begin(),boundaries.end(),position)-boundaries.begin()-1;
            const auto b=std::upper_bound(shifted.begin(),shifted.end(),position)-shifted.begin()-1;
            const int cap_a=std::max(0,boundaries[a+1]-boundaries[a]-2);
            const int cap_b=std::max(0,shifted[b+1]-shifted[b]-2);
            const int loc=target[u]<=1 ? 0 : std::min(int(std::lround(beta*stubs)),cap_a+cap_b);
            const int part_a=std::min(cap_a,std::max(loc-cap_b,loc/2+((loc%2)&&(position%2))));
            local[a].insert(local[a].end(),part_a,u);
            local[num_a+b].insert(local[num_a+b].end(),loc-part_a,u);
            pooled.insert(pooled.end(),stubs-loc,u);
            first=last;
        }
        for(auto& bucket:local){
            pair_stubs(bucket,bucket,true);
            pooled.insert(pooled.end(),bucket.begin(),bucket.end());
        }
        bag.swap(pooled);
        pair_stubs(bag,bag,true);
    }

    void initial(double strength, double alpha, double p_intra, double p_global) {
        check_block_volume();
        if (p_global>0.) {
            pack_global_static(p_global);
            check_block_volume();
        }
        const int k = blocks.k, n = int(rem.size());
        std::vector<std::vector<int>> groups(k), stubs(std::size_t(k)*k);
        std::vector<I> volumes(k);
        for (int u = 0; u < n; ++u) {
            groups[blocks.labels[u]].push_back(u);
            volumes[blocks.labels[u]] += rem[u];
        }
        std::vector<I> original(k), left(k);
        std::vector<int> assigned(k), capacity(k);
        std::vector<std::pair<double,int>> preference(k);
        for (int a = 0; a < k; ++a) {
            for (int b = 0; b < k; ++b) {
                original[b] = left[b] = remaining_quota(a,b) * (a == b ? 2 : 1);
                if (left[b] < 0 || left[b] > volumes[a])
                    throw std::invalid_argument("invalid block quota");
                stubs[std::size_t(a)*k+b].reserve(left[b]);
            }
            if (std::accumulate(left.begin(), left.end(), I(0)) != volumes[a])
                throw std::invalid_argument("block quota volume mismatch");
            if (!volumes[a]) continue;
            auto& vertices = groups[a];
            std::shuffle(vertices.begin(), vertices.end(), rng);
            std::stable_sort(vertices.begin(), vertices.end(), [&](int u,int v){return target[u] > target[v];});
            for (int u : vertices) {
                int need = rem[u];
                if (!need) continue;
                for (int b = 0; b < k; ++b) {
                    capacity[b] = std::max(0, int(groups[b].size()) - (a == b));
                    const double fraction = double(rem[u])*double(original[b])/double(volumes[a]);
                    const I whole = static_cast<I>(fraction);
                    preference[b] = {fraction - whole,b};
                    assigned[b] = int(std::min({I(need), I(capacity[b]), left[b], whole}));
                    need -= assigned[b];
                    left[b] -= assigned[b];
                }
                std::sort(preference.begin(), preference.begin()+k, std::greater<std::pair<double,int>>{});
                for (int j = 0; need && j < k; ++j) {
                    const int b = preference[j].second;
                    if (assigned[b] == capacity[b] || !left[b]) continue;
                    ++assigned[b]; --left[b]; --need;
                }
                std::sort(preference.begin(), preference.begin()+k, [&](auto p, auto r) {
                    return std::tie(left[p.second],p.second) > std::tie(left[r.second],r.second);
                });
                for (int j = 0; need && j < k; ++j) {
                    const int b = preference[j].second;
                    const int take = int(std::min({I(need), I(capacity[b]-assigned[b]), left[b]}));
                    assigned[b] += take;
                    left[b] -= take;
                    need -= take;
                }
                for (int b = 0; b < k; ++b) {
                    if (!assigned[b]) continue;
                    auto& bag = stubs[std::size_t(a)*k+b];
                    bag.insert(bag.end(), assigned[b], u);
                }
            }
        }
        std::vector<int> rank(strength>0. || p_intra>0. ? n : 0);
        for (int a=0; a<k; ++a)
            for(int b=a+1; b<k; ++b)pair_stubs(stubs[std::size_t(a)*k+b],stubs[std::size_t(b)*k+a],false);
        for (int a=0; a<k; ++a)
            pair_intra(stubs[std::size_t(a)*k+a],groups[a],rank,strength,alpha,p_intra);
        check_block_volume();
    }

    bool augment(int u, int v) {
        if (edges.empty()) return false;
        std::size_t best = edges.size();
        int bx = -1, by = -1;
        double improved = -std::numeric_limits<double>::infinity();
        auto consider = [&](std::size_t pos) {
            auto edge = edges[pos];
            for (auto [x,y] : {edge, Edge{edge.second,edge.first}}) {
                if (x==u || x==v || y==u || y==v || !legal(u,x) || !legal(v,y)) continue;
                const std::array<I,3> ids = {blocks.block(x,y),blocks.block(u,x),blocks.block(v,y)};
                const double benefit = blocks.gain(ids,1);
                if (benefit > improved) { improved = benefit; best = pos; bx = x; by = y; }
            }
        };
        std::uniform_int_distribution<std::size_t> edge(0, edges.size()-1);
        for (int i = 0; i < 64; ++i) consider(edge(rng));
        if (best == edges.size()) {
            for (std::size_t i = 0; i < edges.size() && best == edges.size(); ++i) consider(i);
        }
        if (best == edges.size()) return false;
        index.erase(bx,by);
        index.add(u,bx);
        index.add(v,by);
        blocks.apply(std::array<I,3>{blocks.block(bx,by),blocks.block(u,bx),blocks.block(v,by)},1);
        edges[best] = {u,bx};
        edges.emplace_back(v,by);
        --rem[u];
        --rem[v];
        return true;
    }

    bool finish(I& direct_edges, I& augmentations) {
        const int k = blocks.k, n = int(rem.size());
        using Entry = std::pair<int,int>;
        std::vector<std::set<Entry>> outstanding(k);
        auto insert = [&](int u) {
            if (rem[u]) outstanding[blocks.labels[u]].emplace(rem[u],u);
        };
        auto erase = [&](int u) {
            if (outstanding[blocks.labels[u]].erase({rem[u],u}) != 1)
                throw std::logic_error("missing residual queue item");
        };
        for (int u = 0; u < n; ++u) insert(u);
        while (true) {
            Entry top{0,-1};
            for (const auto& bucket : outstanding)
                if (!bucket.empty()) top = std::max(top,*bucket.rbegin());
            const int u = top.second;
            if (u < 0) break;
            erase(u);
            Entry best{0,-1}, next{0,-1};
            bool best_deficit = false;
            for (int b = 0; b < k; ++b) {
                const auto& bucket = outstanding[b];
                if (bucket.empty()) continue;
                next = std::max(next,*bucket.rbegin());
                const I id = slot(blocks.labels[u],b,k);
                const bool deficit = blocks.counts[id] < quotas[id];
                int probes = 0;
                for (auto it = bucket.rbegin(); it != bucket.rend() && probes < 48; ++it, ++probes) {
                    if (!legal(u,it->second)) continue;
                    if (best.second < 0 || std::tie(deficit,*it) > std::tie(best_deficit,best)) {
                        best = *it;
                        best_deficit = deficit;
                    }
                    break;
                }
            }
            if (best.second >= 0) {
                int v = best.second;
                erase(v);
                add(u,v);
                insert(v);
                ++direct_edges;
            } else {
                int v = next.second;
                if (v >= 0) erase(v);
                else {
                    if (rem[u] < 2) return false;
                    v = u;
                }
                if (!augment(u,v)) return false;
                if (v != u) insert(v);
                ++augmentations;
            }
            insert(u);
        }
        return std::none_of(rem.begin(),rem.end(),[](int d){return d != 0;});
    }
};

class WideBlockWeights {
    std::vector<double> value_, tree_;
public:
    explicit WideBlockWeights(std::vector<double> value)
        : value_(std::move(value)), tree_(value_.size() + 1, 0.) {
        for (I i = 1; i < I(tree_.size()); ++i) {
            tree_[i] += value_[i-1];
            I parent = i + (i & -i);
            if (parent < I(tree_.size())) tree_[parent] += tree_[i];
        }
    }
    void set(I index, double value) {
        double change = value - value_[index];
        value_[index] = value;
        for (I i = index + 1; i < I(tree_.size()); i += i & -i) tree_[i] += change;
    }
    I sample(Rng& rng) const {
        I n = I(value_.size());
        double total = 0.;
        for (I i = n; i; i -= i & -i) total += tree_[i];
        if (!(total > 0.)) return -1;
        double goal = std::generate_canonical<double, 53>(rng) * total;
        I index = 0, step = 1;
        while (step <= n / 2) step *= 2;
        for (; step > 0; step /= 2) {
            I next = index + step;
            if (next <= n && tree_[next] <= goal) {
                goal -= tree_[next];
                index = next;
            }
        }
        return index < n && value_[index] > 0. ? index : -1;
    }
};

struct Alignment {
    const I* degrees;
    BlockState blocks;
    FlatEdgeSet index;
    std::vector<Edge> edges;
    std::vector<std::vector<std::size_t>> bins;
    std::vector<std::size_t> positions;
    Rng rng;

    Alignment(int n, int k, I m, const I* labels, const I* target, const double* q, const I* input, Key seed)
        : degrees(target),blocks(labels,q,k),index(m),
          bins(I(k)*(I(k)+1)/2),positions(m),rng(seed) {
        edges.reserve(m);
        for (I i = 0; i < m; ++i) {
            const int u = input[2*i], v = input[2*i+1];
            if (u < 0 || v >= n || u >= v) throw std::invalid_argument("illegal alignment edge");
            index.add(u,v);
            edges.emplace_back(u,v);
            insert_bin(i,blocks.block(u,v));
        }
    }

    void insert_bin(std::size_t e,I b) {
        auto& bin = bins[b];
        positions[e] = bin.size();
        bin.push_back(e);
        ++blocks.counts[b];
    }

    void erase_bin(std::size_t e,I b) {
        auto& bin = bins[b];
        const std::size_t p = positions[e];
        bin[p] = bin.back();
        positions[bin[p]] = p;
        bin.pop_back();
        --blocks.counts[b];
    }

    bool legal(int a,int b,int c,int d) const {
        return a!=b && a!=c && a!=d && b!=c && b!=d && c!=d &&
               !(degrees[a]==1 && degrees[c]==1) && !(degrees[b]==1 && degrees[d]==1) &&
               !index.has(a,c) && !index.has(b,d);
    }

    std::array<I,4> swaps(int a,int b,int c,int d) const {
        return {blocks.block(a,b),blocks.block(c,d),blocks.block(a,c),blocks.block(b,d)};
    }

    void replace(std::size_t i,std::size_t j,int a,int b,int c,int d) {
        const auto ids = swaps(a,b,c,d);
        index.erase(a,b);
        index.erase(c,d);
        index.add(a,c);
        index.add(b,d);
        erase_bin(i,ids[0]);
        erase_bin(j,ids[1]);
        edges[i] = {a,c};
        edges[j] = {b,d};
        insert_bin(i,ids[2]);
        insert_bin(j,ids[3]);
    }

    I merge_neutral(int n) {
        if (edges.empty()) return 0;
        Forest forest(n);
        std::vector<unsigned char> redundant(edges.size());
        for (std::size_t i=0; i<edges.size(); ++i)
            redundant[i] = !forest.join(edges[i].first,edges[i].second);
        int root=0;
        for (int v=1; v<n; ++v) if (forest.count(v)>forest.count(root)) root=v;
        root=forest.find(root);
        std::vector<std::vector<std::size_t>> donors(bins.size());
        std::vector<I> candidate(n,-1);
        auto hub_score = [&](std::size_t i) { auto [u,v]=edges[i]; return degrees[u]+degrees[v]; };
        for (std::size_t i=0; i<edges.size(); ++i) {
            auto [a,b]=edges[i];
            const int part = forest.find(a);
            if (part==root && redundant[i]) donors[blocks.block(a,b)].push_back(i);
        }
        for (std::size_t i=0; i<edges.size(); ++i) {
            auto [a,b]=edges[i];
            const int part=forest.find(a);
            if (part==root || donors[blocks.block(a,b)].empty()) continue;
            if (candidate[part]<0 || hub_score(i)>hub_score(candidate[part])) candidate[part]=i;
        }
        I count=0;
        for (I pos : candidate) {
            if (pos<0) continue;
            auto [a,b]=edges[pos];
            auto& pool=donors[blocks.block(a,b)];
            if (pool.empty()) continue;
            const std::size_t start=pool.size()>8 ? pool.size()-8 : 0;
            auto it=std::max_element(pool.begin()+start,pool.end(),
                                     [&](auto i,auto j){return hub_score(i)<hub_score(j);});
            const std::size_t donor=*it;
            auto [c,d]=edges[donor];
            if (blocks.labels[c]==blocks.labels[a]) std::swap(c,d);
            const auto ids=swaps(a,b,c,d);
            if (!legal(a,b,c,d)) continue;
            if (ids[0]!=ids[2] || ids[1]!=ids[3])
                throw std::logic_error("neutral merge changed block counts");
            *it=pool.back();
            pool.pop_back();
            replace(pos,donor,a,b,c,d);
            ++count;
        }
        return count;
    }

    I improve(int rounds, I& rounds_used) {
        if (edges.size()<2 || bins.size()==1) return 0;
        std::vector<double> weights(bins.size());
        auto surplus = [&](I id){return std::max(0.,double(blocks.counts[id])-blocks.q[id]);};
        for (std::size_t b=0;b<weights.size();++b) weights[b]=surplus(b);
        WideBlockWeights choice(std::move(weights));
        std::uniform_int_distribution<std::size_t> uniform(0,edges.size()-1);
        auto draw = [&](I block) {
            const auto& pool=bins[block];
            std::uniform_int_distribution<std::size_t> pick(0,pool.size()-1);
            auto degree_sum=[&](std::size_t i) { const auto [u,v]=edges[i]; return degrees[u]+degrees[v]; };
            auto best=pool[pick(rng)];
            for (std::size_t i=1;i<std::min<std::size_t>(4,pool.size());++i) {
                const auto candidate=pool[pick(rng)];
                if (degree_sum(candidate)<degree_sum(best)) best=candidate;
            }
            return best;
        };
        I total=0;
        for (int round=0;round<rounds;++round) {
            ++rounds_used;
            I accepted=0;
            for (std::size_t trial=0;trial<edges.size();++trial) {
                const I over=choice.sample(rng);
                if (over<0) break;
                if (bins[over].empty()) { choice.set(over,0.); continue; }
                const std::size_t i=draw(over);
                const auto [a,b]=edges[i];
                double best=1e-12;
                std::size_t best_j=i;
                int x=-1,y=-1;
                for (int next=0;next<3;++next) {
                    const I bucket=next<2 ? choice.sample(rng) : -1;
                    const std::size_t j=bucket>=0 && !bins[bucket].empty() ? draw(bucket) : uniform(rng);
                    if (i==j) continue;
                    const auto edge=edges[j];
                    for (auto [c,d] : {edge,Edge{edge.second,edge.first}}) {
                        if (!legal(a,b,c,d)) continue;
                        const double gain=blocks.gain(swaps(a,b,c,d),2);
                        if (gain>best) {best=gain;best_j=j;x=c;y=d;}
                    }
                }
                if (best_j==i) continue;
                const auto ids=swaps(a,b,x,y);
                replace(i,best_j,a,b,x,y);
                for (I id:ids) choice.set(id,bins[id].empty() ? 0. : surplus(id));
                ++accepted;
            }
            total+=accepted;
            if (!accepted) break;
        }
        return total;
    }
};
}  // namespace direct

OHB int ohb_direct_g0(int n,int k,I m,std::uint64_t seed,double strength,double alpha,double p_intra,double p_global,
                      const I* labels,const I* target,const I* projected,const double* q,I* out,I* counts) {
    try {
        if (n<1 || k<1 || k>n || m<0 || m>I(n)*(n-1)/2 || !(strength>=0. && strength<=.95) || !(alpha>=0. && alpha<=1.)
            || !(p_intra>=0. && p_intra<=1.) || !(p_global>=0. && p_global<=1.))
            throw std::invalid_argument("invalid direct graph dimensions");
        if (std::accumulate(target,target+n,I(0))!=2*m)
            throw std::invalid_argument("target total degree disagrees with edge count");
        direct::Realization graph(n,k,m,labels,target,projected,q,seed);
        graph.initial(strength,alpha,p_intra,p_global);
        counts[0]=graph.edges.size();
        counts[1]=counts[2]=counts[3]=0;
        if (!graph.finish(counts[1],counts[2])) {
            counts[3]=1;
            throw std::logic_error("direct augmentation cannot realize exact degrees without a size-2 component");
        }
        if (I(graph.edges.size())!=m) throw std::logic_error("direct graph edge total changed");
        counts[4]=graph.intra_packed;
        counts[5]=graph.global_packed;
        counts[6]=0;
        for (std::size_t i=0;i<graph.blocks.counts.size();++i)
            counts[6]+=std::abs(projected[i]-graph.blocks.counts[i]);
        direct::save(graph.edges,out);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"OHB direct G0: %s\n",error.what());
        return 1;
    }
}

OHB int ohb_direct_triangles(int n,I m,const I* edges,const I* degrees,int threads,I* output) {
    try {
        if(n<1 || m<0 || threads<1)throw std::invalid_argument("invalid triangle-count dimensions");
        auto first=[&](int a,int b){
            return degrees[a]<degrees[b] || (degrees[a]==degrees[b] && a<b);
        };
        std::vector<std::size_t> offsets(n+1);
        for(I i=0;i<m;++i){
            const I a=edges[2*i],b=edges[2*i+1];
            if(a<0 || a>=b || b>=n)throw std::invalid_argument("invalid triangle-count edge");
            ++offsets[(first(int(a),int(b))?a:b)+1];
        }
        std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
        std::vector<int> neighbors(m);
        auto cursor=offsets;
        for(I i=0;i<m;++i){
            int a=int(edges[2*i]),b=int(edges[2*i+1]);
            if(!first(a,b))std::swap(a,b);
            neighbors[cursor[a]++]=b;
        }
        #pragma omp parallel for num_threads(threads) schedule(guided)
        for(int a=0;a<n;++a)
            std::sort(neighbors.begin()+offsets[a],neighbors.begin()+offsets[a+1]);
        I triangles=0;
        #pragma omp parallel for num_threads(threads) schedule(guided) reduction(+:triangles)
        for(int a=0;a<n;++a)for(auto i=offsets[a];i<offsets[a+1];++i){
            const int b=neighbors[i];
            auto x=offsets[a],y=offsets[b];
            while(x<offsets[a+1] && y<offsets[b+1]){
                const int u=neighbors[x],v=neighbors[y];
                if(u==v){++triangles;++x;++y;}
                else if(u<v)++x;
                else ++y;
            }
        }
        *output=triangles;
        return 0;
    }catch(const std::exception& error){
        std::fprintf(stderr,"OHB triangle count: %s\n",error.what());
        return 1;
    }
}

OHB int ohb_align_blocks(int n,int k,I m,int rounds,std::uint64_t seed,
                         const I* labels,const I* target,const double* q,I* edges,I* counts) {
    try {
        if (n<1 || k<1 || k>n || m<0 || rounds<0 || rounds>16)
            throw std::invalid_argument("invalid block alignment dimensions");
        direct::Alignment graph(n,k,m,labels,target,q,edges,seed);
        counts[0]=graph.merge_neutral(n);
        counts[2]=0;
        counts[1]=graph.improve(rounds,counts[2]);
        direct::save(graph.edges,edges);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"OHB align blocks: %s\n",error.what());
        return 1;
    }
}


// Store each edge with an outer later endpoint once in an oriented CSR.
// A row is consumed only after all labels it can reference have been fixed.
OHB int ohb_sequential_attach(int n, I m, int nc, int k, const I* edges, const I* order,
        const double* degree, double mass, I* labels, double eta, const double* uniforms) {
    try {
        if(n < 1 || nc < 1 || nc > n || m < 0 || k < 1 || !std::isfinite(eta) || eta < 0.)
            throw std::invalid_argument("invalid sequential attachment dimension");
        if(k == 1) {
            std::fill(labels, labels+n, I(0));
            return 0;
        }
        std::vector<int> rank(n, -1);
        std::vector<double> volumes(k);
        for(int i=0; i<n; ++i) {
            const I u = order[i];
            if(u < 0 || u >= n || rank[u] != -1) throw std::invalid_argument("invalid attachment order");
            rank[u] = i;
            if(i < nc) {
                if(labels[u] < 0 || labels[u] >= k) throw std::invalid_argument("invalid seed label");
                volumes[labels[u]] += degree[u];
            } else if(labels[u] != -1) throw std::invalid_argument("outer node already labeled");
        }
        std::vector<I> offsets(n-nc+1);
        auto orient = [&](I a, I b) {
            if(rank[a] > rank[b]) std::swap(a,b);
            return std::pair<I,int>{a, rank[b]-nc};
        };
        for(I j=0; j<m; ++j) {
            const I a = edges[2*j], b = edges[2*j+1];
            if(a < 0 || a >= b || b >= n) throw std::invalid_argument("invalid attachment edge");
            const auto row = orient(a,b).second;
            if(row >= 0) ++offsets[row+1];
        }
        std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
        std::vector<int> earlier(offsets.back());
        auto write = offsets;
        for(I j=0; j<m; ++j) {
            const auto [u,row] = orient(edges[2*j],edges[2*j+1]);
            if(row >= 0) earlier[write[row]++] = int(u);
        }
        std::vector<int> counts(k);
        std::vector<double> scores(k);
        for(int i=nc; i<n; ++i) {
            const I v = order[i];
            const int row = i-nc;
            std::fill(counts.begin(), counts.end(), 0);
            for(I j=offsets[row]; j<offsets[row+1]; ++j) ++counts[labels[earlier[j]]];
            const double coeff = mass>0. ? degree[v]/(2.*mass) : 0.;
            double max_score = -std::numeric_limits<double>::infinity();
            for(int g=0; g<k; ++g) {
                scores[g] = eta*(counts[g]-coeff*volumes[g]);
                max_score = std::max(max_score,scores[g]);
            }
            // The categorical softmax law equals independent Gumbel argmax.
            double total = 0.;
            for(double& score : scores) {
                score = std::exp(score-max_score);
                total += score;
            }
            double draw = uniforms[row]*total;
            int g = 0;
            while(g+1 < k && (draw -= scores[g]) >= 0.) ++g;
            labels[v] = g;
            volumes[g] += degree[v];
        }
        return 0;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"OHB sequential attachment: %s\n",error.what());
        return 1;
    }
}
