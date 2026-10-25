// Integration smoke test for the real graph guards, search, and reclamation.
// Built by the normal Linux BufANN build (unlike the standalone core tests).
#include "bufann/inplace_graph_ops.h"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace diskann::inplace;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template<typename T> class ScalarL2 final : public diskann::Distance<T> {
 public:
    float compare(const T* a, const T* b, unsigned dim) const override {
        float sum = 0;
        for (unsigned i = 0; i < dim; ++i) {
            const float delta = static_cast<float>(a[i]) - b[i];
            sum += delta * delta;
        }
        return sum;
    }
};

template<typename T> void run(const std::string& heap, const std::string& metadata) {
    constexpr unsigned dim = 8, degree = 8, count = 24;
    ScalarL2<T> distance;
    uint32_t reused;
    {
        InPlaceGraphStore store;
        store.init(dim, degree, sizeof(T), 4096, 2, heap, 4, 10, true, 128, 1, .10);
        std::vector<uint32_t> ids;
        for (uint32_t n = 0; n < count; ++n) ids.push_back(n);
        store.allocate_nodes_batch(ids.data(), ids.size());
        for (uint32_t n = 0; n < count; ++n) {
            NodeRID rid;
            auto frame = store.pin_page_for_node(n, WRITE, &rid);
            auto guard = frame.write_guard();
            auto node = guard.write_node(rid);
            CHECK(node.valid() && node.node_id() == n);
            std::vector<T> coords(dim, static_cast<T>(n));
            node.set_coords(coords.data());
            const uint32_t neighbors[] = {(n + 1) % count, (n + count - 1) % count};
            node.set_neighbors(neighbors, 2);
        }
        store.publish_nodes_batch(ids.data(), ids.size());
        store.set_entry_point(0);
        InPlaceSearchScratch scratch;
        scratch.init(dim, 0, sizeof(T), count, degree, 4);
        std::vector<T> query(dim, static_cast<T>(11));
        std::vector<diskann::Neighbor> results;
        graph_iterate_to_fixed_point<T>(query.data(), count, {0}, 4, &store,
                                        dim, &distance, &scratch, results);
        CHECK(!results.empty() && results.front().id == 11);

        // Change coordinates and edges through a normal node write guard.
        {
            NodeRID rid;
            auto frame = store.pin_page_for_node(11, WRITE, &rid);
            auto guard = frame.write_guard();
            auto node = guard.write_node(rid);
            query.assign(dim, static_cast<T>(40));
            node.set_coords(query.data());
            const uint32_t neighbors[] = {10, 12, 13};
            node.set_neighbors(neighbors, 3);
        }
        graph_inter_insert_immediate<T>(11, {10, 12, 13}, &store,
                                        degree, 32, 1.2f, dim, &distance);
        CHECK(store.transition_active_to_delete_pending(10));
        store.remove_deleted_edges_full_scan(1);
        CHECK(!store.is_active(10));
        for (uint32_t n = 0; n < count; ++n) {
            if (!store.is_active(n)) continue;
            NodeRID rid;
            auto frame = store.pin_page_for_node(n, READ, &rid);
            auto guard = frame.read_guard();
            auto node = guard.read_node(rid);
            CHECK(node.valid() && node.node_id() == n);
            for (uint16_t e = 0; e < node.degree(); ++e) CHECK(node.neighbors()[e] != 10);
        }
        reused = store.allocate_node();
        CHECK(reused == 10);
        {
            NodeRID rid;
            auto frame = store.pin_page_for_node(reused, WRITE, &rid);
            auto guard = frame.write_guard();
            auto node = guard.write_node(rid);
            CHECK(node.valid() && node.node_id() == reused && node.degree() == 0);
            std::vector<T> coords(dim, static_cast<T>(70));
            node.set_coords(coords.data());
            const uint32_t neighbors[] = {0, 11};
            node.set_neighbors(neighbors, 2);
        }
        store.publish_node(reused);
        store.flush();
        store.save_snapshot(metadata);
    }
    {
        InPlaceGraphStore store;
        store.init(dim, degree, sizeof(T), 4096, 2, heap, 4, 10, false, 128, .20, .10);
        store.load_snapshot(metadata);
        CHECK(store.num_active() == count);
        NodeRID rid;
        auto frame = store.pin_page_for_node(reused, READ, &rid);
        auto guard = frame.read_guard();
        auto node = guard.read_node(rid);
        CHECK(node.valid() && node.node_id() == reused && node.degree() == 2);
        CHECK(node.neighbors()[0] == 0 && node.neighbors()[1] == 11);
        for (unsigned d = 0; d < dim; ++d) CHECK(node.coords<T>()[d] == static_cast<T>(70));
    }
}

int main() {
    char path[] = "/tmp/bufann-graph-mini-pages-XXXXXX";
    const int descriptor = mkstemp(path);
    if (descriptor < 0) return 1;
    close(descriptor);
    const std::string metadata = std::string(path) + ".meta";
    int status = 0;
    try {
        run<uint8_t>(path, metadata);
        run<int8_t>(path, metadata);
        run<float>(path, metadata);
        std::cout << "PASS: graph search, update, deletion, ID reuse, snapshot reload for uint8/int8/float\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        status = 1;
    }
    unlink(path);
    unlink(metadata.c_str());
    return status;
}
