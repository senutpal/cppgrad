#include "nn.hpp"
#include <iostream>
#include <vector>

using namespace std;

int main() {
    MLP model(3, {4, 4, 1});
    size_t mark = tape.size();

    vector<vector<double>> xs = {
        {2.0, 3.0, -1.0},
        {3.0, -1.0, 0.5},
        {0.5, 1.0, 1.0},
        {1.0, 1.0, -1.0},
    };
    vector<double> ys = {1.0, -1.0, -1.0, 1.0};

    cout << "step\tloss\n";
    for (int step = 0; step < 100; ++step) {
        Value loss(0.0);
        for (size_t i = 0; i < xs.size(); ++i) {
            vector<Value> x(xs[i].begin(), xs[i].end());
            Value diff = model(x)[0] - ys[i];
            loss = loss + diff.pow(2);
        }

        model.zero_grad();
        loss.backward();
        for (const auto &p : model.parameters())
            p.data() -= 0.02 * p.grad();

        if (step % 20 == 0 || step == 99)
            cout << step << "\t" << loss.data() << "\n";

        tape.resize(mark);
    }

    cout << "\ntarget\tpred\n";
    for (size_t i = 0; i < xs.size(); ++i) {
        vector<Value> x(xs[i].begin(), xs[i].end());
        double pred = model(x)[0].data();
        cout << (ys[i] >= 0 ? " " : "") << ys[i] << "\t"
             << (pred >= 0 ? " " : "") << pred << "\n";
    }
}
