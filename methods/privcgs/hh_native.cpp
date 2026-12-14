#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define HH_API extern "C" __declspec(dllexport)
#else
#define HH_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using I = std::int64_t;
using Key = std::uint64_t;
using Index = std::size_t;
constexpr Index none = std::numeric_limits<Index>::max();

// A compressed binary radix tree on (degree, UINT32_MAX - working vertex ID).
// Branch masks strictly decrease down a path. A tree on k keys has 2k-1 nodes.
class MaxQueue {
    struct Node {
        Key key = 0, mask = 0;
        Index child[2] = {none, none};
    };
    std::vector<Node> tree;
    std::vector<Index> free;
    Index root = none;

    Index make(Node node) {
        if (free.empty()) {
            tree.push_back(node);
            return tree.size() - 1;
        }
        Index i = free.back();
        free.pop_back();
        tree[i] = node;
        return i;
    }

public:
    explicit MaxQueue(Index capacity) {
        tree.reserve(2 * capacity);
        free.reserve(2 * capacity);
    }

    bool empty() const { return root == none; }

    void push(Key key) {
        if (empty()) {
            root = make({key});
            return;
        }
        Index leaf = root;
        while (tree[leaf].mask)
            leaf = tree[leaf].child[(key & tree[leaf].mask) != 0];
        const Key difference = tree[leaf].key ^ key;
        if (!difference) throw 1;
        const Key split = Key(1) << (63 - __builtin_clzll(difference));
        Index current = root, parent = none;
        int side = 0;
        while (tree[current].mask > split) {
            parent = current;
            side = (key & tree[current].mask) != 0;
            current = tree[current].child[side];
        }
        const int above = (key & split) != 0;
        const Index added = make({key});
        Node branch;
        branch.mask = split;
        branch.child[above] = added;
        branch.child[1 - above] = current;
        const Index index = make(branch);
        if (parent == none) root = index;
        else tree[parent].child[side] = index;
    }

    Key pop() {
        if (empty()) throw 1;
        Index grandparent = none, parent = none, leaf = root;
        while (tree[leaf].mask) {
            grandparent = parent;
            parent = leaf;
            leaf = tree[leaf].child[1];
        }
        const Key key = tree[leaf].key;
        free.push_back(leaf);
        if (parent == none) root = none;
        else {
            const Index sibling = tree[parent].child[0];
            if (grandparent == none) root = sibling;
            else tree[grandparent].child[1] = sibling;
            free.push_back(parent);
        }
        return key;
    }
};

Key key_for(I degree, I node) {
    return (static_cast<Key>(degree) << 32) |
           (std::numeric_limits<std::uint32_t>::max() - static_cast<Key>(node));
}

I degree_of(Key key) { return static_cast<I>(key >> 32); }

I node_of(Key key) {
    return std::numeric_limits<std::uint32_t>::max() - static_cast<std::uint32_t>(key);
}

void counting_pass(I n, I m, const I* input, I* output, int endpoint,
                   std::vector<I>& offset) {
    std::fill(offset.begin(), offset.end(), 0);
    for (I i = 0; i < m; ++i) ++offset[input[2*i+endpoint]+1];
    for (I v = 0; v < n; ++v) offset[v+1] += offset[v];
    for (I i = 0; i < m; ++i) {
        const I j = offset[input[2*i+endpoint]]++;
        output[2*j] = input[2*i];
        output[2*j+1] = input[2*i+1];
    }
}
}  // namespace

// (n,m) is bounded by the signed 32-bit vertex interface, so 2*m fits int64.
HH_API int ohb_hh_realize(I n, I m, const I* target, I* output) noexcept {
    if (n < 0 || n > std::numeric_limits<std::int32_t>::max() ||
        m < 0 || m > n*(n-1)/2) return 1;
    try {
        I sum = 0, positive = 0;
        for (I v = 0; v < n; ++v) {
            const I d = target[v];
            if (d < 0 || d >= n) return 1;
            sum += d;
            positive += d > 0;
        }
        if (sum != 2*m) return 1;
        if (!m) return 0;

        MaxQueue queue(positive);
        for (I v = 0; v < n; ++v)
            if (target[v]) queue.push(key_for(target[v], v));

        std::vector<Key> updates;
        I count = 0;
        while (!queue.empty()) {
            const Key pivot = queue.pop();
            const I u = node_of(pivot);
            updates.clear();
            for (I remaining = degree_of(pivot); remaining > 0; --remaining) {
                if (queue.empty() || count >= m) return 2;
                const Key next = queue.pop();
                const I v = node_of(next);
                output[2*count] = std::min(u,v);
                output[2*count+1] = std::max(u,v);
                ++count;
                if (degree_of(next) > 1)
                    updates.push_back(key_for(degree_of(next)-1,v));
            }
            for (const Key key : updates) queue.push(key);
        }
        if (count != m) return 2;
        std::vector<I> scratch(2*m), offset(n+1);
        counting_pass(n,m,output,scratch.data(),1,offset);
        counting_pass(n,m,scratch.data(),output,0,offset);
        return 0;
    } catch (...) {
        return 3;
    }
}

